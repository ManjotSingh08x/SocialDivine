# Build the pipemon daemon/client. Needs only gcc and libc (both present on JetPack).
#   make          -> bin/pipemon         (optimised; warnings are not fatal, so a newer/older gcc never blocks the build)
#   make strict   -> bin/pipemon         with -Werror (used by the tests)
#   make debug    -> bin/pipemon-debug   with AddressSanitizer + UndefinedBehaviorSanitizer
CC ?= gcc
WARN = -std=c11 -Wall -Wextra -Wshadow -Wformat=2 -Wno-format-nonliteral
OPT = -O2

bin/pipemon: src/pipemon.c | bin
	$(CC) $(WARN) $(OPT) $(EXTRA) -o $@ $<

strict: EXTRA = -Werror
strict: clean bin/pipemon

debug: bin/pipemon-debug

bin/pipemon-debug: src/pipemon.c | bin
	$(CC) $(WARN) -Werror -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -o $@ $<

bin:
	mkdir -p bin

clean:
	rm -rf bin

.PHONY: strict debug clean
