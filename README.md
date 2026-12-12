# somax-char

Turn a 3D body scan into a rigged, textured game character.

<img src="docs/screenshot.png" alt="The app fitting the body model to a scan" width="600">

A local web app fits NVIDIA's [SOMA-X](https://github.com/NVlabs/SOMA-X) body model to your scan.
Front and profile pictures can shape the head and colour the face. You can bake the scan's texture,
add HairDeck hair, preview demo animations, then export FBX, GLB and .blend files with three LODs,
eyeballs and a 78-joint skeleton.

## Requirements

- Windows 10 or 11
- [uv](https://docs.astral.sh/uv/) (installs Python 3.11 for you). If it's missing, `install.bat` offers to install it.
- [Git for Windows](https://git-scm.com) with [git-lfs](https://git-lfs.com) (included in recent Git for Windows)
- An NVIDIA GPU with CUDA is recommended. CPU-only works, but fitting is much slower.
- [Blender](https://www.blender.org) (tested with 5.2), for the export only. If the app can't find Blender,
  it asks for the path; you can change it later with "set Blender path" under Export.
- About 4 GB of disk space for the Python packages and the models.

## Install

```bat
git clone https://github.com/staross333/somax-char.git
cd somax-char
install.bat
```

On a machine without an NVIDIA GPU, use `install.bat cpu`.

`install.bat` does the following:

1. creates `.venv` with Python 3.11
2. installs torch (CUDA 12.6 build, or the CPU build)
3. clones SOMA-X into `ext\SOMA-X` at a fixed commit
4. installs the packages in `requirements.txt`, plus SOMA-X itself
5. downloads frommhr's weights from Hugging Face into `ext\frommhr`

You can run it again at any time: steps that are already done are skipped.

To check the install:

```bat
.venv\Scripts\python.exe scripts\check_install.py
```

The first SOMA fit (or this check) downloads SOMA-X's model assets from Hugging Face
(`nvidia/soma-x`, about 800 MB) into `~\.cache\huggingface`.

Optional extras:

- **Demo animations:** `.venv\Scripts\python.exe scripts\fetch_anims.py` downloads a few BONES-SEED clips
  into `data\anims`. They are under BONES-SEED's own terms. Exports include whichever of these clips are there;
  other files in the folder are not exported.
- **Hair:** a few HairDeck hairstyles are included in `data\hair`; put more HairDeck GLBs there to add them.
- **Models:** a pack of 3D models is available from the
  [models-v1 release](https://github.com/staross333/somax-char/releases/tag/models-v1).

## Run

```bat
run_app.bat
```

This starts the app and opens http://127.0.0.1:8765 once it's ready. Set `PORT` to use another port.

### Usage 

- Generate a 3D-mesh using a local workflow (e.g. [Trellis](https://www.youtube.com/watch?v=o7VJnIN31Ds)) or online (e.g. [hunyuan](https://3d.hunyuan.tencent.com))
- Use a reference image of the character in A-pose, with minimal, skin-tight clothing, no hair and no accessories, uniform lighting and a clean background.
- Optional reference images of the face can be provided to replace the model face.

- **Models:** a pack of 3D models is available from the
  [models-v1 release](https://github.com/staross333/somax-char/releases/tag/models-v1).

### A-pose correction

SOMA-X's own A-pose has bent elbows and a forward head. The "A-pose correction" slider replaces it with the
scan's back, neck and shoulder posture and straight arms: 0 keeps SOMA-X's pose, 1 (the default) is the full
correction. Exports use the corrected pose as their rest (bind) pose, and also include it as an `APose` clip.

## Credits

- [SOMA-X](https://github.com/NVlabs/SOMA-X) (NVIDIA), Apache-2.0: the body model, mesh, rig and eyes.
- [frommhr](https://huggingface.co/zjgkkn/frommhr), Apache-2.0: reads the head shape and colours from
  front and profile pictures. Its code ships in `ext/frommhr` unchanged; its weights are downloaded at install.
- [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe) (Google), Apache-2.0.
- [HairDeck](https://github.com/hyz317/HairDeck), Apache-2.0: the hair assets and spring-chain layout.
- [three.js](https://threejs.org), MIT: the web viewer.
- [Blender](https://www.blender.org), GPL: runs the export script. It is not included.
- [BONES-SEED](https://huggingface.co/datasets/bones-studio/seed) (Bones Studio): the optional demo animations.

See [NOTICE](NOTICE) for details.

## Licence

Apache-2.0, see [LICENSE](LICENSE). The face preset pictures in `data/Faces` were generated with
Google Gemini and are not covered by this licence.
