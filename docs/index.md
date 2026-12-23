# muvis-align

<img src="images/muvis-align-logo.png" alt="muvis-align logo" width="160" align="right">

Image registration pipeline for large volume EM and LM datasets, built on
[multiview-stitcher](https://github.com/multiview-stitcher/multiview-stitcher), with
a napari plugin.

muvis-align handles x-y stitching and z reconstruction across image modalities, is
designed for datasets in the terabyte range, and reads and writes the
[OME-Zarr](https://ngff.openmicroscopy.org/) next-generation file format throughout.

![A registered sample in the muvis-align napari plugin](images/napari/registered.png)

New to muvis-align? Watch the [video tutorial](https://www.youtube.com/watch?v=CQI60OYpDpc) (YouTube): the napari plugin, step by step on a sample.

## HPC installation: local browser access

With an account on a Slurm cluster (HPC) that has Apptainer, you can use the napari plugin in your web browser
without installing Python or muvis-align yourself: it runs on the cluster, in a container.

You need:

- ssh access to the cluster's login node, ideally with an
  [SSH key](https://docs.github.com/en/authentication/connecting-to-github-with-ssh/generating-a-new-ssh-key-and-adding-it-to-the-ssh-agent)
  so you are not asked for your password
- a terminal: on Windows Git Bash (part of [Git for Windows](https://gitforwindows.org/)), on macOS and Linux the
  built-in one
- the scripts `xpra-connect.sh`, `xpra-run.sh` and `xpra-pull.sh` together in one folder: download the
  [repository as a ZIP](https://github.com/ccp-volume-em/muvis-align/archive/refs/heads/main.zip) and unzip it
  (or clone it)

Then, in that folder, run (on Windows in Git Bash, or as `.\xpra-connect.sh ...` from PowerShell):

```bash
bash xpra-connect.sh <user>@<login node>
```

The first time, this builds the container on the cluster, which takes longer. It then starts a job and opens napari
with the plugin in your browser, where you open your data from the cluster's storage. Closing napari ends the job;
Ctrl-C in the terminal disconnects and offers to cancel it. Add `--pull` to update to the latest version.
Your cluster's support team can tell you the login node's name and whether Apptainer is available; see
[On a Slurm cluster](technical.md#on-a-slurm-cluster) for the options.

## Installation

### From napari

The simplest way: in [napari](https://napari.org/), open **Plugins → Install/Uninstall Plugins...**, search for
`muvis-align` and install it.
It is also listed on the [napari hub](https://napari-hub.org/plugins/muvis-align).

### With pip

muvis-align needs Python 3.12 or later.

```bash
pip install muvis-align
```

Or, with napari and Qt, and the optional registration methods (Elastix, ANTs and CPD) included:

```bash
pip install "muvis-align[all]"
```

The command-line script (`run.py`), the example project files (`resources/`) and the
notebooks (`notebooks/`) are in the [source repository](https://github.com/ccp-volume-em/muvis-align),
not the pip package, so clone it to use those.

### Upgrading

- **napari**: open **Plugins → Install/Uninstall Plugins...** and update `muvis-align`, then restart napari.
- **pip**: `pip install -U muvis-align` (or `pip install -U "muvis-align[all]"`).
- **Docker**: `docker pull quay.io/ccp-volume-em/muvis-align-xpra:latest`.
- **Slurm cluster**: add `--pull` to `xpra-connect.sh`.

From 0.8.0 the plugin and the command line use one project file, the one the plugin saves (see
[Project File Structure](pipeline.md#project-file-structure)). A project saved by an earlier plugin still opens; a
setting it no longer has is kept and reported. A command-line parameter file with `general` and a list of
`operations` is refused, with an error saying how to convert it into project files. The
[release notes](https://github.com/ccp-volume-em/muvis-align/releases/tag/v0.8.0) list what was removed.

## Where the napari plugin runs

### On your own machine

Install the plugin [from napari](#from-napari): napari, the plugin and your data are all on your own machine.

```mermaid
flowchart LR
    hub["napari hub"] -- "install plugin" --> napari
    subgraph local["Your machine"]
        data[("Data")] --> napari["napari<br>+ muvis-align"]
    end
```

### In a container on your own machine

With [Docker](https://www.docker.com/), the Xpra image runs napari with the plugin in a container and shows it in
your browser, without installing Python. Mount your data folder at `/data`:

```bash
docker run --rm -p 9876:9876 -v "<data folder>:/data" quay.io/ccp-volume-em/muvis-align-xpra:latest
```

Then open `http://localhost:9876/` in a new browser tab, and open your data from `/data`. Closing napari stops the
container. See [the Xpra container](technical.md#interactive-interface-with-xpra-container) for how the image is
built.

```mermaid
flowchart LR
    subgraph local["Your machine"]
        direction LR
        data[("Data")] -- "mounted at /data" --> napari
        subgraph container["Docker container"]
            napari["napari + muvis-align<br>Xpra server"]
        end
        napari -- "port 9876" --> browser["Browser<br>localhost:9876"]
    end
```

### In a container on a cluster

On a Slurm cluster with Apptainer, `xpra-connect.sh` on your own machine builds the container on the cluster,
starts it in a job and opens napari in your browser through an ssh tunnel; your data stays on the cluster's storage.
See the [quick start](#hpc-installation-local-browser-access).

```mermaid
flowchart LR
    subgraph local["Your machine"]
        script["xpra-connect.sh"]
        browser["Browser<br>localhost:9876"]
    end
    subgraph hpc["Cluster"]
        login["Login node<br>Slurm"]
        subgraph container["Apptainer container<br>(compute node)"]
            napari["napari + muvis-align<br>Xpra server"]
        end
        data[("Cluster storage")] --> napari
    end
    script -- "ssh: build, submit job" --> login
    login -- "starts job" --> napari
    napari -- "ssh tunnel" --> browser
```

## Three ways to run it

| | |
|---|---|
| **[napari plugin](napari_guide.md)** | Load a dataset, inspect the source layout, preview a single pair or the fused result, and run each step interactively. This is what to use to work out the parameters; on a cluster it needs no install (see the [quick start](#hpc-installation-local-browser-access)). |
| **[Command-line pipeline](pipeline.md)** | A project file, as the plugin saves it, run with `python run.py project.yml`. This is what to use for batch and cluster runs. |
| **[Jupyter notebooks](notebooks.md)** | The registration classes driven step by step from Python, from a complete pipeline to feature-matching and overlap visualisation. This is what to use to script a custom workflow or look inside a registration. |

The plugin and the pipeline share one project file: a project set up in the plugin runs
as it is with `python run.py project.yml`.

The plugin can also run in a container, shown in the browser through Xpra: see
[where the napari plugin runs](#where-the-napari-plugin-runs).

## Getting started

1. Install as above, or without Python use the [quick start](#hpc-installation-local-browser-access) on a cluster.
2. Open the napari plugin and follow the [step-by-step guide](napari_guide.md)
   to set up a project and work out your parameters. To try it first, open a
   [sample](napari_guide.md#following-along-on-the-sample) from **File → Open Sample → muvis-align**.
3. For batch runs, run the project file the plugin saved (or one of the examples under `resources/`)
   with the [command-line pipeline](pipeline.md).
4. To work from Python, start with `pipeline.ipynb` in the [notebooks](notebooks.md).

## For AI coding agents

A skill teaches coding agents to use muvis-align: choosing settings, writing project files and calling it
from Python. In Claude Code:

```
/plugin marketplace add ccp-volume-em/muvis-align
/plugin install muvis-align@muvis-align
```

Other agents that read `SKILL.md` skills can use the
[skills/muvis-align](https://github.com/ccp-volume-em/muvis-align/tree/main/skills/muvis-align) folder as it is.

For working on muvis-align itself, the repository's `AGENTS.md` holds the conventions to follow, and
`.claude/skills/` the longer how-tos (e.g. `napari-ui-capture`: drive the plugin from a script and screenshot it);
Claude Code picks both up when it works in a checkout.

## Reference

- [napari plugin](napari_guide.md) - the interactive interface
- [Pipeline parameters](pipeline.md) - every option the YAML file accepts
- [Notebooks](notebooks.md) - worked examples and debugging workflows
- [Technical overview](technical.md) - how the source implements NGFF, lazy data, FAIR metadata and resumable runs
- [API reference](references.md) - generated from the source
- [Poster](poster.md) - project background and results

## Links

- Source: [github.com/ccp-volume-em/muvis-align](https://github.com/ccp-volume-em/muvis-align)
- Generated documentation: [deepwiki.com/ccp-volume-em/muvis-align](https://deepwiki.com/ccp-volume-em/muvis-align)
- multiview-stitcher: [github.com/multiview-stitcher/multiview-stitcher](https://github.com/multiview-stitcher/multiview-stitcher)

Distributed under the MIT licence.
