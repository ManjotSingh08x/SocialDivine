#!/usr/bin/env bash
# kratos wrapper for pilot_keeper.sh: headless environment for the colab CLI (file keyring; the OAuth login is done
# once by the user: `ssh -t kratos 'PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring ~/.local/bin/colab sessions'`)
# and rclone (~/bin). Code is rsynced from the laptop to ~/social/colab (never edited on kratos).
#   tmux new -d -s pilot_keeper 'bash ~/social/colab/kratos_keeper.sh'
export PATH="$HOME/bin:$HOME/.local/bin:$PATH"
export PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
exec bash "$here/pilot_keeper.sh" >> ~/.cache/socialdivine_colab_pack/pilot_keeper.log 2>&1
