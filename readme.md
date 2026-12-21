# SHAKE

SHAKE runs a character-level RNN on the calculator. Select **Load Model** from
the menu, choose one of the detected model AppVars, then choose **Start Chat**.
Only AppVars whose data starts with the `RNNWIEGHTS` signature are listed.

## Model AppVar format

All values use the calculator's native byte order and IEEE-754 32-bit floats.
The AppVar data is laid out in this order:

1. The 10 ASCII bytes `RNNWIEGHTS` (no null terminator).
2. `vocab_size` as a 32-bit integer.
3. `hidden_size` as a 32-bit integer.
4. `vocab_size` vocabulary bytes.
5. `wxh`: `hidden_size * vocab_size` floats, row-major.
6. `whh`: `hidden_size * hidden_size` floats, row-major.
7. `why`: `vocab_size * hidden_size` floats, row-major.
8. `bh`: `hidden_size` floats.
9. `by`: `vocab_size` floats.

The loader currently accepts vocabulary and hidden dimensions up to 128. Use
**Load Model** again to switch models; generation progress is shown as completed
characters over the configured output length.
