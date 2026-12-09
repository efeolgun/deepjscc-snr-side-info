# Design notes

Some comments, messages and generated files cite a design decision by number, such as D41. This file says in one line what each cited number means.

- D28: The JPEG2000 baseline uses the same grids as the network. V7 covers -5 to 20 dB in 1 dB steps. V8 covers 0 to 20 dB in 2 dB steps, with offsets from -4 to 4 dB and 1 to 64 pilots.
- D41: On Rayleigh fading, G comes from V1 with 5 fading draws and L from V2 with 2 draws. `scripts/claims.py` recomputes G on the first 2 draws and marks any claim whose value or rule result changes.
- D43: The third question asks which side's SNR error costs more, the encoder side or the decoder side. The claims GainMinusLossOffsetEnc and GainMinusLossOffsetDec measure it.
- D45: The digital link is compared with the network by their losses, not their levels. The loss of the digital link is its PSNR at the true SNR minus its PSNR at the estimated SNR. The digital link has no seeds, so the seed range comes from the network only. The 21.8 % share of `inst` training side values outside 0 to 20 dB is a design number, computed in `scripts/design_numbers.py`.
- D46: The report keeps the main figure with G and L for every seed, and the diagram of the link. The text is cut to fit the page limit.
- D49: The report keeps the model name `robust` for consistency with the code, results and figures. It appears only as a model name in code font. The style check rejects "robust" as an ordinary word.
