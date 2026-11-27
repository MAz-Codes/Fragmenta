# Upgrading to Fragmenta 2.0

Fragmenta 2.0 comes as an app you download: no Python and no terminal. You can move to it, or keep running from source. Either way your models, LoRAs, projects and audio are kept.

## Move to the app

1. Download the file for your system from the [latest release](https://github.com/MAz-Codes/Fragmenta/releases/latest) and open it. The [README](../README.md#download-the-app) has the first-open steps for Mac and Windows.
2. In Fragmenta, open **Settings → Import**, choose your old Fragmenta folder and tick what to bring: models, LoRAs, projects, generated audio and your CLAP vocabulary. Nothing in the old folder gets overwritten.
3. Check that everything arrived, then delete the old folder.

Performance channels, presets and MIDI mappings:

- **Windows and Linux:** the app picks them up by itself the first time it opens.
- **Mac, or if they didn't appear:** update the old folder first (see below) and start it once. After that, Import offers them too.

The app keeps its data outside the app itself:

| System | Folder |
|---|---|
| macOS | `~/Library/Application Support/FragmentaDesktop` |
| Windows | `%LOCALAPPDATA%\FragmentaDesktop` |
| Linux | `~/.local/share/FragmentaDesktop` |

## Keep running from source

1. Install [Python 3.14](https://www.python.org/downloads/) if you don't have it. Fragmenta 1.2 and older used 3.11.
2. In your Fragmenta folder, run `git pull`.
3. Start Fragmenta with the same script as before. The first start rebuilds `venv/`, which can download up to about 8 GB.

The update notice in 1.2 and 1.3 says a major upgrade can't be installed with `git pull`. With Python 3.14 installed, it can.
