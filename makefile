# ----------------------------
# Makefile Options
# ----------------------------

NAME = SHAKE
ICON = icon.png
DESCRIPTION = "Fully on-calc RNN"
COMPRESSED = NO

CFLAGS = -Wall -Wextra -Oz
CXXFLAGS = -Wall -Wextra -Oz
HAS_PRINTF = NO
# ----------------------------

include $(shell cedev-config --makefile)
