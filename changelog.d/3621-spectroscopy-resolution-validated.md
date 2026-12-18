Fixed
- **`Spectroscopy` refuses a resolution that is not finite and positive (#3621).** `resolution=0`, a negative value, NaN, inf, or an array holding any of them was accepted and gave an undefined line-spread function. It now raises `ValueError`, with the same rule the batched path already applied, from one shared helper.
