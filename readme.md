# SHAKE

SHAKE runs a character-level RNN on the calculator. Select **Load Model** from
the menu, choose one of the detected model AppVars, then choose **Start Chat**.
Only AppVars whose data starts with the `RNNWEIGHTS` signature are listed.

## Rust file details:
You can attempt to use the rust if you would like, or use any known RNN training utility. The issue with the RUST is it will have to be modified as the file it read from was hardcoded. Just make sure that if you use a different training utility, the output of the model is the same.

## Model AppVar format

All values use the calculator's native byte order and IEEE-754 32-bit floats. If you want to convert something, just use the python script to convert the output of the rust file.
The AppVar data is laid out in this order:

1. The 10 ASCII bytes `RNNWEIGHTS` (no null terminator).
2. `vocab_size` as a 32-bit integer.
3. `hidden_size` as a 32-bit integer.
4. `vocab` vocabulary bytes.
5. `wxh`: `hidden_size * vocab_size` floats, row-major.
6. `whh`: `hidden_size * hidden_size` floats, row-major.
7. `why`: `vocab_size * hidden_size` floats, row-major.
8. `bh`: `hidden_size` floats.
9. `by`: `vocab_size` floats.

The loader currently accepts vocabulary and hidden dimensions up to 128. Use
**Load Model** again to switch models; generation progress is shown as completed
characters over the configured output length.

If you want, use SHAKE.8xv as a reference for what an appvar should look like.
