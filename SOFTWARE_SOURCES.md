# Software Source Records

This file records external software identities that are material to the
workflow but are not copied wholesale into this repository.

## CFTree / CGAL AlphaWrap

Tree-crown reconstruction invoked the AlphaWrap executable integrated by
`CFTree`.

| Record | Value |
| --- | --- |
| Source repository | `https://github.com/NoahAlting/CFTree.git` |
| Recorded local source commit | `13be34b412a2f83f3ec1c89487665120348bb9d9` |
| Component used | `src/reconstruction/AlphaWrap/` (`awrap_points`) |
| Licence recorded by dependency | GPL-3.0 |

The compiled `awrap_points` executable was found locally, but is not committed
here because it is a platform-specific build product. The fixed source commit
and its documented CMake build procedure provide the distributable dependency
record.

## ForestGALES / `fgr`

| Record | Value |
| --- | --- |
| Package used locally | `fgr` version `1.0` |
| Local installed-package build record | `R 4.0.2`, built `2022-02-18 18:40:36 UTC`, Windows |
| URL recorded by installed package | `https://github.com/tom-locatelli/fgr` |
| Official acquisition route | `https://www.forestresearch.gov.uk/tools-and-resources/fthr/forestgales/` (submit the Forest Research form; the package is sent by email after acceptance of terms). |
| Author distribution instruction | Install the supplied `fgr_1.0.zip` using `install.packages(file.choose(), repos=NULL)` and read the accompanying licence document. |
| Locally staged record | `FGtest/fgr/package_record/`, including the licence and author-provided v1.0 documentation. |

The fgr package binary is not
redistributed in this repository; a reproducer must obtain it through the
official Forest Research distribution route and install it as instructed by
the authors. The accompanying licence is GPLv3 with a Commons Clause condition
restricting commercial use.
