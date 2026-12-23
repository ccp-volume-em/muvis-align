# muvis-align

<img src="https://raw.githubusercontent.com/ccp-volume-em/muvis-align/main/docs/images/muvis-align-logo.png" alt="muvis-align logo" width="160" align="right">

[![License MIT](https://img.shields.io/github/license/ccp-volume-em/muvis-align?color=green)](https://github.com/ccp-volume-em/muvis-align/raw/main/LICENSE.md)
[![DOI](https://zenodo.org/badge/github/852659782.svg)](https://doi.org/10.5281/zenodo.24926726)
[![PyPI](https://img.shields.io/pypi/v/muvis-align.svg?color=green)](https://pypi.org/project/muvis-align)
[![Python Version](https://img.shields.io/pypi/pyversions/muvis-align.svg?color=green)](https://python.org)
[![tests](https://github.com/ccp-volume-em/muvis-align/actions/workflows/test_and_deploy.yml/badge.svg?branch=main&event=push)](https://github.com/ccp-volume-em/muvis-align/actions/workflows/test_and_deploy.yml)
[![codecov](https://codecov.io/gh/ccp-volume-em/muvis-align/branch/main/graph/badge.svg)](https://codecov.io/gh/ccp-volume-em/muvis-align)
[![npe2](https://img.shields.io/badge/plugin-npe2-blue?link=https://napari.org/stable/plugins/index.html)](https://napari.org/stable/plugins/index.html)
[![Copier](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/copier-org/copier/master/img/badge/badge-grayscale-inverted-border-purple.json)](https://github.com/copier-org/copier)

Image registration pipeline for large volume EM and LM datasets, built on
[multiview-stitcher], with a [napari] plugin, a command-line pipeline and Jupyter notebooks.

![A registered sample in the muvis-align napari plugin](https://raw.githubusercontent.com/ccp-volume-em/muvis-align/main/docs/images/napari/registered.png)

## Documentation

Main documentation: [ccp-volume-em.github.io/muvis-align](https://ccp-volume-em.github.io/muvis-align/)

Generated documentation: [deepwiki.com/ccp-volume-em/muvis-align](https://deepwiki.com/ccp-volume-em/muvis-align)

Video tutorial: [the napari plugin, step by step](https://www.youtube.com/watch?v=CQI60OYpDpc) (YouTube)

## Quick start in your browser (Slurm cluster, no install)

The napari plugin can run in a container on a Slurm cluster (HPC), shown in your browser through [Xpra], without
installing Python or muvis-align yourself. This needs Apptainer on the cluster, ssh access to its login node
(preferably with an ssh key), and the `xpra-*.sh` scripts together in one folder on your own machine: download this
[repository as a ZIP](https://github.com/ccp-volume-em/muvis-align/archive/refs/heads/main.zip) and unzip it, or
clone it.

From your own machine, one command builds the container on the cluster if needed, starts the job, and opens napari
in your browser (on Windows in Git Bash, or as `.\xpra-connect.sh ...` from PowerShell):

```
bash xpra-connect.sh <user>@<login node> [folder on the cluster, default: muvis-align] [--pull]
```

Or step by step, on the cluster's login node in a folder with [xpra-pull.sh] and [xpra-run.sh]:

```
bash xpra-pull.sh     # once, and to update the container
bash xpra-run.sh      # starts the job and prints how to connect from your own machine
```

See the [documentation](https://ccp-volume-em.github.io/muvis-align/technical/#on-a-slurm-cluster) for details.

## Installation

### From napari

The simplest way: in [napari], open *Plugins > Install/Uninstall Plugins...*, search for `muvis-align` and
install it. It is listed on the [napari hub](https://napari-hub.org/plugins/muvis-align).

### With pip

muvis-align needs Python 3.12 or later. Install it via [pip]:

```
pip install muvis-align
```

To install `muvis-align` with napari and Qt, and the optional registration methods (Elastix, ANTs
and CPD), use:

```
pip install "muvis-align[all]"
```

The command-line script, example project files and notebooks are in this repository,
not the pip package: see the [documentation](https://ccp-volume-em.github.io/muvis-align/).

To upgrade, update the plugin in napari's plugin manager, or run `pip install -U muvis-align`. From 0.8.0 the plugin
and the command line use one project file; a former command-line parameter file (with `general` and `operations`)
needs converting, as the [upgrade notes](https://ccp-volume-em.github.io/muvis-align/#upgrading) explain.

### For AI coding agents

A skill teaches coding agents to use muvis-align: choosing settings, writing project files and calling it
from Python. In Claude Code:

```
/plugin marketplace add ccp-volume-em/muvis-align
/plugin install muvis-align@muvis-align
```

Other agents that read `SKILL.md` skills can use the [skills/muvis-align](skills/muvis-align) folder as it is.

## Contributing

Contributions are very welcome. Tests can be run with [tox], please ensure
the coverage at least stays the same before you submit a pull request.

For coding agents working on muvis-align itself, [AGENTS.md](AGENTS.md) holds the conventions to follow, and
`.claude/skills/` the longer how-tos (e.g. `napari-ui-capture`: drive the plugin from a script and screenshot it);
Claude Code picks both up when it works in a checkout.

## Use of AI

Though completely human-designed and created, generative AI coding assistants were used in developing this software, including tests and documentation.
All changes are directed and approved by a maintainer, and checked by automated tests where applicable.

## Citation

If you use muvis-align in your work, please cite it via its Zenodo DOI: [10.5281/zenodo.24926726](https://doi.org/10.5281/zenodo.24926726).

## License

Distributed under the terms of the [MIT] license,
"muvis-align" is free and open source software

## Issues

If you encounter any problems, please [file an issue] along with a detailed description.

For support and discussion, please use the [Image.sc](https://forum.image.sc) forum and post to the forum with the tag 'muvis-align'.

----------------------------------

This [napari] plugin was generated with [copier] using the [napari-plugin-template].

[multiview-stitcher]: https://github.com/multiview-stitcher/multiview-stitcher
[napari]: https://github.com/napari/napari
[copier]: https://copier.readthedocs.io/en/stable/
[napari-plugin-template]: https://github.com/napari/napari-plugin-template
[MIT]: http://opensource.org/licenses/MIT
[tox]: https://tox.readthedocs.io/en/latest/
[pip]: https://pypi.org/project/pip/
[Xpra]: https://xpra.org/
[xpra-pull.sh]: https://github.com/ccp-volume-em/muvis-align/blob/main/xpra-pull.sh
[xpra-run.sh]: https://github.com/ccp-volume-em/muvis-align/blob/main/xpra-run.sh
[file an issue]: https://github.com/ccp-volume-em/muvis-align/issues
