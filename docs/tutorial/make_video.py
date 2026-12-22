"""Record the narrated napari tutorial from storyboard.yml.

    python docs/tutorial/make_video.py [--storyboard docs/tutorial/storyboard.yml] [--check] [--parts NAME ...]

Speaks each step's narration with Piper, drives the plugin through the steps while ffmpeg records the window, then
lays each clip at its step's start and writes build/tutorial.mp4 and build/tutorial.srt. Each tab is a part, recorded
to build/parts/ and joined behind the storyboard's title card: only a part whose steps (or pauses, voice) changed is recorded again, or only those named
with --parts, after replaying the steps before it without waiting. --check only checks that every tab and widget the
storyboard names exists, without recording. Needs: pip install piper-tts imageio-ffmpeg
(Piper is GPL: a tool for making the video, not a muvis-align dependency).
"""
import argparse
import ctypes
import hashlib
import logging
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import wave

import imageio_ffmpeg
import napari
import yaml
from qtpy.QtCore import QPoint, QRect, QSize, Qt, QTimer
from qtpy.QtGui import QColor, QCursor, QPainter, QPen
from qtpy.QtWidgets import QApplication, QMessageBox, QToolTip, QWidget

TUTORIAL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(os.path.dirname(TUTORIAL_DIR))
sys.path.insert(0, os.path.join(REPO_DIR, 'testing'))
from napari_ui_capture import answer_message_boxes, end_process  # noqa: E402

BUILD_DIR = os.path.join(TUTORIAL_DIR, 'build')
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
# silence before the first step
LEAD_IN = 1.5
MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP, MOUSEEVENTF_WHEEL, WHEEL_DELTA = 0x2, 0x4, 0x800, 120
PARTS_DIR = os.path.join(BUILD_DIR, 'parts')
# replaying the steps before a part: the same actions, without the pace a viewer needs
pace = {'fast': False}
# pixels a second
MOUSE_SPEED = 700


class ClickMarker(QWidget):
    """A semi-transparent dot where the mouse clicks, fading out: a click from code shows nothing of its own."""
    SIZE = 40
    HOLD = 0.3
    FADE = 0.4

    def __init__(self):
        super().__init__(None, Qt.WindowType.FramelessWindowHint | Qt.WindowType.WindowStaysOnTopHint
                         | Qt.WindowType.Tool | Qt.WindowType.WindowTransparentForInput)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.resize(self.SIZE, self.SIZE)
        self.opacity = 0
        self.started = 0
        # timer-driven, so it keeps fading while the click's operation runs its own event loop
        self.timer = QTimer(self)
        self.timer.setInterval(20)
        self.timer.timeout.connect(self.advance)

    def click_at(self, point):
        self.move(point.x() - self.SIZE // 2, point.y() - self.SIZE // 2)
        self.started = time.monotonic()
        self.opacity = 1
        self.show()
        # above the viewer, which is on top as well
        self.raise_()
        self.timer.start()

    def advance(self):
        elapsed = time.monotonic() - self.started
        self.opacity = max(min(1 - (elapsed - self.HOLD) / self.FADE, 1), 0)
        if self.opacity == 0:
            self.timer.stop()
            self.hide()
        self.update()

    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(255, 190, 0, int(140 * self.opacity)))
        painter.drawEllipse(self.rect().adjusted(1, 1, -1, -1))


def make_project():
    """The guide's 2D section sample as a fresh project: the test project, on a copy of the repository's data/S000."""
    project_dir = os.path.join(BUILD_DIR, 'project')
    shutil.rmtree(project_dir, ignore_errors=True)
    # a copy beside the project, so the input shows as a short relative path, without the user's own folders
    shutil.copytree(os.path.join(REPO_DIR, 'data', 'S000'), os.path.join(project_dir, 'data', 'S000'))
    with open(os.path.join(REPO_DIR, 'tests', 'muvis_align_project.yml')) as file:
        params = yaml.safe_load(file)
    params['input_output']['input_path'] = 'data/S000/*.zarr'
    project_path = os.path.join(project_dir, 'muvis_align_project.yml')
    with open(project_path, 'w') as file:
        yaml.safe_dump(params, file, sort_keys=False)
    return project_path.replace('\\', '/')


def speak(steps, voice_name, pronounce, sentence_pause):
    """Each step's narration as a WAV, kept by its text: only changed lines are spoken again."""
    from piper_tts import PiperVoice, SynthesisConfig
    voice_dir = os.path.join(BUILD_DIR, 'voices')
    audio_dir = os.path.join(BUILD_DIR, 'audio')
    os.makedirs(audio_dir, exist_ok=True)
    model_path = os.path.join(voice_dir, voice_name + '.onnx')
    if not os.path.exists(model_path):
        subprocess.run([sys.executable, '-m', 'piper_tts.download_voices', voice_name,
                        '--download-dir', voice_dir], check=True)
    voice = None
    for step in steps:
        text = step['say']
        # a colon or semicolon gets an odd catch in the voice; a comma's short pause reads them as intended
        text = re.sub(r'\s*[:;]', ',', text)
        for word, spoken in pronounce.items():
            # punctuation after raw phonemes is dropped, pause and all, unless it is inside their brackets
            text = re.sub(re.escape(word) + r'([,.;:!?]?)',
                          lambda match, spoken=spoken: spoken[:-2].rstrip() + match[1] + ' ]]' if spoken.endswith(']]')
                          else spoken + match[1], text)
        key = hashlib.sha1(f'{voice_name}\n{sentence_pause}\n{text}'.encode()).hexdigest()[:16]
        step['audio'] = os.path.join(audio_dir, key + '.wav')
        if not os.path.exists(step['audio']):
            voice = voice or PiperVoice.load(model_path)
            with wave.open(step['audio'], 'wb') as wav_file:
                voice.synthesize_wav(text, wav_file, SynthesisConfig(sentence_silence=sentence_pause))
        with wave.open(step['audio'], 'rb') as wav_file:
            step['duration'] = wav_file.getnframes() / wav_file.getframerate()


def check_storyboard(steps, widget):
    """Every tab and widget named: a renamed one fails here, naming its step, not partway through a recording."""
    param_widgets = widget.interface.param_widgets
    problems = []
    for index, step in enumerate(steps, 1):
        names = list(step.get('set', {})) + [step[action] for action in ('point', 'click') if action in step]
        problems += [f'step {index}: no widget {name!r}' for name in names if name not in param_widgets]
        if 'tab' in step and step['tab'] not in widget.tab_labels:
            problems.append(f'step {index}: no tab {step["tab"]!r}')
    if problems:
        raise ValueError('storyboard out of date:\n' + '\n'.join(problems))


def wait_until(moment):
    # Qt keeps painting meanwhile, so the recording shows the view as it changes
    while time.monotonic() < moment:
        QApplication.processEvents()
        time.sleep(0.02)


def point_at(native_widget, rect=None):
    """Glide the mouse onto a widget (or a rect of it) at a hand's pace, so the video shows what is used next."""
    target = native_widget.mapToGlobal((rect or native_widget.rect()).center())
    # a tooltip left open covers the row below it, hiding that row's label from the mouse
    QToolTip.hideText()
    if pace['fast']:
        QCursor.setPos(target)
        QApplication.processEvents()
        return
    start = QCursor.pos()
    distance = ((target.x() - start.x()) ** 2 + (target.y() - start.y()) ** 2) ** 0.5
    seconds = min(max(distance / MOUSE_SPEED, 0.5), 1.5)
    began = time.monotonic()
    share = 0
    while share < 1:
        share = min((time.monotonic() - began) / seconds, 1)
        # eased in and out, as a hand moves
        eased = share * share * (3 - 2 * share)
        QCursor.setPos(QPoint(round(start.x() + (target.x() - start.x()) * eased),
                              round(start.y() + (target.y() - start.y()) * eased)))
        wait_until(time.monotonic() + 0.015)
    wait_until(time.monotonic() + 0.4)


def press_button(button, marker):
    point_at(button)
    if pace['fast']:
        # at once, so the replay waits for what the click runs
        button.click()
        return
    marker.click_at(QCursor.pos())
    # shown pressed for a moment; its clicked signal follows from the event loop, as a user's click would
    button.animateClick()


def view_point(viewer, world_point):
    """Where a world position (y, x) is drawn on the view, in the view widget's own pixels."""
    canvas = viewer.window._qt_viewer.canvas.native
    camera = viewer.scene.camera
    center, zoom = camera.center[-2:], camera.zoom
    return canvas, QRect(QPoint(round((world_point[1] - center[1]) * zoom + canvas.width() / 2),
                                round((world_point[0] - center[0]) * zoom + canvas.height() / 2)), QSize(1, 1))


def click_view(viewer, world_point, marker):
    """A real click on the view: the plugin picks a pair from the view's own events."""
    point_at(*view_point(viewer, world_point))
    marker.click_at(QCursor.pos())
    ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    wait_until(time.monotonic() + 0.08)
    ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def drag_view(viewer, world_point, offset, marker):
    """A real drag on the view by a world offset (y, x): in napari's transform mode it moves the selected layer."""
    end_point = [world_point[0] + offset[0], world_point[1] + offset[1]]
    point_at(*view_point(viewer, world_point))
    marker.click_at(QCursor.pos())
    ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    point_at(*view_point(viewer, end_point))
    ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)


def scroll_view(viewer, world_point, notches, marker):
    """Drag a world position (y, x) to the middle of the view, then zoom in there (positive notches) with the mouse
    wheel: napari zooms towards the pointer, so a point left at the edge would stay there."""
    canvas, rect = view_point(viewer, world_point)
    point_at(canvas, rect)
    marker.click_at(QCursor.pos())
    ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
    point_at(canvas, QRect(canvas.rect().center(), QSize(1, 1)))
    ctypes.windll.user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
    for _ in range(abs(notches)):
        ctypes.windll.user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, WHEEL_DELTA * (1 if notches > 0 else -1), 0)
        wait_until(time.monotonic() + (0.05 if pace['fast'] else 0.25))


def click_here(marker):
    marker.click_at(QCursor.pos())
    if not pace['fast']:
        wait_until(time.monotonic() + 0.15)


def run_step(step, widget, viewer, project_path, marker):
    interface = widget.interface
    # a tab the plugin has already moved on to needs no click
    if 'tab' in step and widget.currentIndex() != widget.tab_labels.index(step['tab']):
        tab_index = widget.tab_labels.index(step['tab'])
        point_at(widget.tabBar(), widget.tabBar().tabRect(tab_index))
        click_here(marker)
        widget.setCurrentIndex(tab_index)
    for name, value in step.get('set', {}).items():
        param_widget = interface.param_widgets[name].widget
        point_at(param_widget.native)
        click_here(marker)
        param_widget.value = value.replace('{project}', project_path) if isinstance(value, str) else value
    if 'point' in step:
        # resting on the label brings up the setting's tooltip, its description; a table has no label
        param_widget = interface.param_widgets[step['point']].widget
        labeled = param_widget._labeled_widget()
        label = labeled._label_widget if labeled is not None and labeled._label_widget.visible else None
        point_at(label.native if label is not None and label.value.strip() else param_widget.native)
        # Qt's tooltip delay, so it shows before the narration moves on
        wait_until(time.monotonic() + 0.8)
    if 'click' in step:
        button = interface.param_widgets[step['click']].widget.native
        if not button.isEnabled():
            raise RuntimeError(f'{step["click"]} is disabled at this step')
        press_button(button, marker)
    if 'click_view' in step:
        click_view(viewer, step['click_view'], marker)
        wait_until(time.monotonic() + 0.3)
        selected = [interface.params['registration'][name] for name in ('reg_preview_image1', 'reg_preview_image2')]
        logging.info(f'tutorial: view click picked pair {selected}')
    if 'scroll_view' in step:
        scroll_view(viewer, step['scroll_view']['at'], step['scroll_view']['notches'], marker)
    if 'layer_tool' in step:
        # napari's mode buttons for the selected layer, in its layer controls
        controls = viewer.window._qt_viewer.controls.widgets[viewer.layers.selection.active]
        press_button(getattr(controls, step['layer_tool'] + '_button'), marker)
    if 'drag_layer' in step:
        drag_view(viewer, step['drag_layer']['from'], step['drag_layer']['by'], marker)
        layer = viewer.layers.selection.active
        logging.info(f'tutorial: dragged, {layer.name} now at {layer.affine.translate}')
    if step.get('hide_shapes'):
        for layer in viewer.layers:
            if isinstance(layer, napari.layers.Shapes):
                layer.visible = False


def start_recording(window, path):
    geometry = window.frameGeometry()
    ratio = window.devicePixelRatioF()
    # even sizes, for H.264
    width, height = int(geometry.width() * ratio) // 2 * 2, int(geometry.height() * ratio) // 2 * 2
    command = [FFMPEG, '-y', '-loglevel', 'error', '-f', 'gdigrab', '-framerate', '15', '-draw_mouse', '1',
               '-offset_x', str(int(geometry.left() * ratio)), '-offset_y', str(int(geometry.top() * ratio)),
               '-video_size', f'{width}x{height}', '-i', 'desktop',
               '-c:v', 'libx264', '-preset', 'ultrafast', '-crf', '18', path]
    return subprocess.Popen(command, stdin=subprocess.PIPE)


def assemble(steps, video_path, output_path, size):
    """The narration clips laid at their steps' starts, over the recording."""
    inputs = ['-i', video_path]
    filters = []
    for index, step in enumerate(steps, 1):
        inputs += ['-i', step['audio']]
        delay = int(step['start'] * 1000)
        filters.append(f'[{index}:a]adelay={delay}|{delay}[a{index}]')
    mix = ''.join(f'[a{index}]' for index in range(1, len(steps) + 1))
    # padded to the video's length, so joined parts keep each part's narration in place
    filters.append(f'{mix}amix=inputs={len(steps)}:normalize=0:duration=longest,apad[audio]')
    width, height = size
    # exactly the storyboard's size, should Windows have kept the window a little smaller
    filters.append(f'[0:v]scale={width}:{height}:force_original_aspect_ratio=decrease,'
                   f'pad={width}:{height}:(ow-iw)/2:(oh-ih)/2[video]')
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', *inputs, '-filter_complex', ';'.join(filters),
                    '-map', '[video]', '-map', '[audio]', '-c:v', 'libx264', '-crf', '26', '-pix_fmt', 'yuv420p',
                    '-c:a', 'aac', '-b:a', '128k', '-shortest', output_path], check=True)


def video_duration(path):
    output = subprocess.run([FFMPEG, '-hide_banner', '-i', path], capture_output=True, text=True).stderr
    hours, minutes, seconds = re.search(r'Duration: (\d+):(\d+):([\d.]+)', output).groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def split_parts(storyboard):
    """A part per tab, from its tab step to the next, each with a hash of what its recording depends on."""
    parts = []
    for step in storyboard['steps']:
        if 'tab' in step or not parts:
            parts.append({'name': f'{len(parts) + 1:02d}_{step.get("tab", "start")}', 'steps': []})
        parts[-1]['steps'].append(step)
    settings = {key: storyboard.get(key) for key in ('voice', 'pronounce', 'pauses', 'answers', 'window')}
    for part in parts:
        part['hash'] = hashlib.sha1(yaml.safe_dump([settings, part['steps']]).encode()).hexdigest()[:16]
        part['video'] = os.path.join(PARTS_DIR, part['name'] + '.mp4')
        part['info'] = os.path.join(PARTS_DIR, part['name'] + '.yml')
    return parts


def is_current(part):
    if not (os.path.exists(part['video']) and os.path.exists(part['info'])):
        return False
    with open(part['info'], encoding='utf-8') as file:
        return yaml.safe_load(file)['hash'] == part['hash']


def make_title(title, first_video, output_path, size):
    """The title card: the logo and title on white, held, then fading into the first part's opening frame."""
    from PIL import Image, ImageDraw, ImageFont

    def font(name, font_size):
        # Segoe UI on Windows, the plugin's own font there; Pillow's font elsewhere
        try:
            return ImageFont.truetype(name, font_size)
        except OSError:
            return ImageFont.load_default(font_size)

    width, height = size
    card = Image.new('RGB', (width, height), 'white')
    logo = Image.open(os.path.join(REPO_DIR, title['logo'])).convert('RGBA')
    logo_height = height * 2 // 5
    logo = logo.resize((logo.width * logo_height // logo.height, logo_height), Image.LANCZOS)
    logo_top = height // 7
    card.paste(logo, ((width - logo.width) // 2, logo_top), logo)
    if 'corner_logo' in title:
        corner_logo = Image.open(os.path.join(REPO_DIR, title['corner_logo'])).convert('RGBA')
        corner_height = height * 3 // 8
        corner_logo = corner_logo.resize((corner_logo.width * corner_height // corner_logo.height, corner_height),
                                         Image.LANCZOS)
        margin = height // 24
        card.paste(corner_logo, (margin, height - margin - corner_height), corner_logo)
    draw = ImageDraw.Draw(card)
    heading_top = logo_top + logo_height + height // 20
    draw.text((width // 2, heading_top), title['heading'], fill='#1a2a4a', anchor='mt',
              font=font('segoeuib.ttf', height // 11))
    draw.text((width // 2, heading_top + height // 8), title['subheading'], fill='#55607a', anchor='mt',
              font=font('segoeui.ttf', height // 26))
    card_path = os.path.join(PARTS_DIR, 'title.png')
    card.save(card_path)
    first_frame_path = os.path.join(PARTS_DIR, 'title_next.png')
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-i', first_video, '-frames:v', '1', first_frame_path],
                   check=True)
    hold, fade = title['hold'], title['fade']
    # encoded as the parts are (15 fps, mono 22050 Hz audio, the same time base), so the join can copy them all
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error',
                    '-loop', '1', '-framerate', '15', '-t', str(hold + fade), '-i', card_path,
                    '-loop', '1', '-framerate', '15', '-t', str(fade), '-i', first_frame_path,
                    '-f', 'lavfi', '-t', str(hold + fade), '-i', 'anullsrc=r=22050:cl=mono',
                    '-filter_complex', f'[0:v][1:v]xfade=transition=fade:duration={fade}:offset={hold},'
                                       'format=yuv420p[video]',
                    '-map', '[video]', '-map', '2:a', '-c:v', 'libx264', '-crf', '26', '-c:a', 'aac', '-b:a', '128k',
                    '-video_track_timescale', '15360', output_path], check=True)


def join_parts(parts, output_path, subtitles_path, title, size):
    """The title card then the parts' videos one after another, and their subtitles moved to where each part
    starts."""
    title_path = os.path.join(PARTS_DIR, '00_title.mp4')
    make_title(title, parts[0]['video'], title_path, size)
    list_path = os.path.join(PARTS_DIR, 'parts.txt')
    with open(list_path, 'w', encoding='utf-8') as file:
        file.writelines(f"file '{os.path.basename(video)}'\n"
                        for video in [title_path] + [part['video'] for part in parts])
    steps = []
    offset = video_duration(title_path)
    for part in parts:
        with open(part['info'], encoding='utf-8') as file:
            info = yaml.safe_load(file)
        steps += [step | {'start': step['start'] + offset} for step in info['steps']]
        offset += video_duration(part['video'])
    write_subtitles(steps, subtitles_path)
    # the subtitles also as a track of the video, which a player can turn on, for a video shared without its .srt
    subprocess.run([FFMPEG, '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', list_path,
                    '-i', subtitles_path, '-map', '0:v', '-map', '0:a', '-map', '1', '-c', 'copy', '-c:s', 'mov_text',
                    '-metadata:s:s:0', 'language=eng', output_path], check=True)


def write_subtitles(steps, path):
    def stamp(seconds):
        millis = int(seconds * 1000)
        return f'{millis // 3600000:02d}:{millis // 60000 % 60:02d}:{millis // 1000 % 60:02d},{millis % 1000:03d}'
    with open(path, 'w', encoding='utf-8') as file:
        for index, step in enumerate(steps, 1):
            file.write(f'{index}\n{stamp(step["start"])} --> {stamp(step["start"] + step["duration"])}\n'
                       f'{step["say"]}\n\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--storyboard', default=os.path.join(TUTORIAL_DIR, 'storyboard.yml'))
    parser.add_argument('--check', action='store_true', help='only check the storyboard against the plugin')
    parser.add_argument('--parts', nargs='*', default=[],
                        help='record only these parts, by tab name (e.g. registration), changed or not')
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    with open(args.storyboard, encoding='utf-8') as file:
        storyboard = yaml.safe_load(file)
    steps = storyboard['steps']
    pauses = storyboard['pauses']
    parts = split_parts(storyboard)
    unknown = [name for name in args.parts if not any(part['name'].endswith('_' + name) for part in parts)]
    if unknown:
        parser.error(f'no part {unknown}; parts: {[part["name"] for part in parts]}')
    to_record = [part for part in parts if any(part['name'].endswith('_' + name) for name in args.parts)] \
        if args.parts else [part for part in parts if not is_current(part)]
    os.makedirs(PARTS_DIR, exist_ok=True)
    if not args.check:
        if not to_record:
            join_parts(parts, os.path.join(BUILD_DIR, 'tutorial.mp4'), os.path.join(BUILD_DIR, 'tutorial.srt'),
                       storyboard['title'], storyboard['window'])
            logging.info('tutorial: every part is current; joined them')
            return
        logging.info(f'tutorial: recording {[part["name"] for part in to_record]}')
        speak([step for part in to_record for step in part['steps']], storyboard['voice'],
              storyboard.get('pronounce', {}), pauses['sentence'])
    project_path = make_project()
    state = {'failed': None}

    viewer = napari.Viewer()
    window = viewer.window._qt_window
    # above the terminal that started it, which would otherwise be recorded
    window.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
    # Qt shows tooltips only in the active window, and the terminal may keep the focus
    window.setAttribute(Qt.WidgetAttribute.WA_AlwaysShowToolTips, True)
    window.show()
    # the window's size, title bar and frame included: resize() sets only the inside
    width, height = storyboard['window']
    frame = window.frameGeometry()
    window.resize(width - (frame.width() - window.width()), height - (frame.height() - window.height()))
    window.move(0, 0)
    _, widget = viewer.window.add_plugin_dock_widget('muvis-align')
    marker = ClickMarker()

    answers = storyboard.get('answers', {})

    def press(box, button):
        # read for a while, then answered with the mouse as a user would
        if not pace['fast']:
            wait_until(time.monotonic() + pauses['popup'])
        if box.text() in answers:
            button = box.button(getattr(QMessageBox.StandardButton, answers[box.text()]))
        press_button(button, marker)
    answer_message_boxes(pauses['popup'], press=press)

    def record(part, lead_in, tail):
        recorder = start_recording(window, part['video'].replace('.mp4', '.mkv'))
        try:
            start = time.monotonic()
            wait_until(start + lead_in)
            for step in part['steps']:
                step['start'] = time.monotonic() - start
                run_step(step, widget, viewer, project_path, marker)
                wait_until(start + step['start'] + step['duration'] + pauses['step'])
                logging.info(f'tutorial: {part["name"]} step at {step["start"]:.1f}s done')
            wait_until(time.monotonic() + tail)
        finally:
            # ffmpeg's own quit key: it finishes the file rather than leaving it truncated
            recorder.communicate(b'q', timeout=60)

    def run():
        try:
            check_storyboard(steps, widget)
            if args.check:
                logging.info('storyboard matches the plugin')
                return
            last = parts.index(to_record[-1])
            for index, part in enumerate(parts[:last + 1]):
                if part in to_record:
                    # a part starts on a new tab: its lead-in is the pause before a new section
                    record(part, LEAD_IN if index == 0 else pauses['section'], 2 if index == len(parts) - 1 else 0)
                else:
                    pace['fast'] = True
                    for step in part['steps']:
                        run_step(step, widget, viewer, project_path, marker)
                    pace['fast'] = False
                    logging.info(f'tutorial: replayed {part["name"]}')
        except Exception as error:
            logging.exception('tutorial: recording failed')
            state['failed'] = error
        finally:
            QTimer.singleShot(500, viewer.close)

    QTimer.singleShot(3000, run)
    napari.run()
    if not args.check and state['failed'] is None:
        for part in to_record:
            assemble(part['steps'], part['video'].replace('.mp4', '.mkv'), part['video'], storyboard['window'])
            with open(part['info'], 'w', encoding='utf-8') as file:
                yaml.safe_dump({'hash': part['hash'], 'steps': [
                    {key: step[key] for key in ('start', 'duration', 'say')} for step in part['steps']]}, file)
        missing = [part['name'] for part in parts if not os.path.exists(part['info'])]
        if missing:
            logging.info(f'tutorial: recorded {[part["name"] for part in to_record]}; not joined, missing {missing}')
        else:
            output_path = os.path.join(BUILD_DIR, 'tutorial.mp4')
            join_parts(parts, output_path, os.path.join(BUILD_DIR, 'tutorial.srt'), storyboard['title'],
                       storyboard['window'])
            logging.info(f'tutorial: wrote {output_path}')
    end_process()


if __name__ == '__main__':
    main()
