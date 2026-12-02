# PR demo: assemble the end-term package from a clean copy of this commit (stub weights) and show the layout the
# guidelines require (section 2). Run from the repo root:
#   nix-shell -p vhs coreutils rsync findutils --run 'vhs endterm/demo.tape'
Output endterm/demo.gif
Set Shell bash
Set FontSize 13
Set Width 1280
Set Height 760
Set TypingSpeed 10ms

Hide
Type "export PS1='$ '; D=$(mktemp -d); git archive HEAD endterm submission | tar -x -C $D; mkdir -p $D/submission/code/XoFTR/src; cd $D; clear" Enter
Sleep 1s
Show

Type "sed -n '/^MODEL_FILES=/,/p100/p' endterm/make_package.sh   # what the default pipeline loads" Enter
Sleep 2s
Type "for f in $(sed -n '/^MODEL_FILES=/,/tif\"/p' endterm/make_package.sh | tr -d '\"' | sed 's/MODEL_FILES=//'); do mkdir -p m/${f%/*}; echo stub > m/$f; done" Enter
Sleep 1s
Type "touch r.pdf p.pdf; bash endterm/make_package.sh out m r.pdf p.pdf | tail -7" Enter
Sleep 4s
Type "find out -maxdepth 2 -not -path '*/code/*' | sort | head -30" Enter
Sleep 3s
Type "find out/container_jetson/models -type f | sort; grep -c . out/MANIFEST.sha256" Enter
Sleep 4s
