# PR demo: the one command on a real host (rs-epyc, H100, native runner because that account has no Docker, and stub
# DISK+LightGlue weights because the real ones are not on that machine). Run from the repo root with E2E_HOSTS set to
# a hosts file that defines "rsepyc":
#   E2E_HOSTS=<hosts file> nix-shell -p vhs python3Packages.pytest --run 'vhs endterm/e2e/demo.tape'
Output endterm/e2e/demo.gif
Set Shell bash
Set FontSize 13
Set Width 1280
Set Height 860
Set TypingSpeed 10ms

Hide
Type `export PS1='$ '; e2e() { endterm/e2e/run.sh "$@" 2>&1 | sed -e "s|$HOME|~|g" -e 's/root1-ProLiant-DL385-Gen11/rs-epyc/g'; }; clear` Enter
Show

Type "endterm/e2e/run.sh --help" Enter
Sleep 4s
Type "clear; python3 -m pytest -q -p no:cacheprovider endterm/e2e   # score.py: format, 30 s deadline, points" Enter
Sleep 3s
Type "clear; e2e --limit 5 rsepyc" Enter
Hide
Sleep 240s
Show
Sleep 8s
