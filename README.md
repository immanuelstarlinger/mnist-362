# MNIST in 362 bytes with 99.06% accuracy

[**mnist362.jelly**](mnist362.jelly) classified **9,906 of 10,000** MNIST test images correctly in the pinned Jelly interpreter, with no invalid answers.

| Program | Correct | Weights | Code and syntax | Total |
| --- | ---: | ---: | ---: | ---: |
| 418-byte project | 9,902 | 337 | 81 | 418 |
| 383/386-byte project, smallest | 9,904 | 290 | 93 | 383 |
| 383/386-byte project, best score | 9,907 | 293 | 93 | 386 |
| **this one** | **9,906** | **274** | **88** | **362** |

SHA-256 `f198ae6052e882266d99a8ec096e9c476989df3fbd214144bd3f35613f3d1d1a`

## What changed

**Smooth slant correction instead of three views.** The 383-byte program scores each image three times with different rounding of the row shifts. Here each pixel is repeated nine times horizontally, the rows are shifted by whole ninths of a pixel, and groups of nine are summed again: `x9µ … ~ṙ"@s€9§`. One view is then enough, for 6 bytes more than plain whole-pixel shifts, instead of 12. In 6-fold cross-validation on the training images this raised a 25-filter network from 9,868 to 9,876 of 10,000 (measured with the two-step version).

**One free weight per filter.** Flipping all signs of a filter does not change its squared response, so one sign per filter carries no information. The program stores 95 of 96 weights per filter. `æ.` multiplies the unpaired last feature by 1. This costs one byte of code and saves 23 bits.

**Fewer filters.** 23 instead of 28. Digits 7, 8 and 9 get three filters, the others two. The last filter omits two more weights, which also count as +1, so 2,183 signs fit into 274 base-250 digits.

**Small savings.** `ZƬ` returns the image and its transpose. `Ä§$~` replaces row moments and rounding.

The weights were trained from random starts. No weights of the 383/386-byte programs were reused, but their three-view idea led to the smooth shift.

## Test-set use

Four new programs were frozen and then scored once on the test images.

| Bytes | Correct | Held-out images, clean | Held-out images, distorted |
| ---: | ---: | ---: | ---: |
| **362** | **9,906** | 9,905 | 9,887 |
| 350 | 9,890 | 9,905 | 9,885 |
| 338 | 9,899 | 9,901 | 9,883 |
| 325 | 9,889 | 9,897 | 9,878 |

The 362-byte file was first by held-out score and by test score. The spread between 350 and 338 bytes shows that a few images either way are chance. Against the 383-byte program it wins 33 images and loses 31.

Earlier rounds compared more programs on the same test images: nine in the 418-byte project, nine in the 383/386-byte project, and more before that.

Weights were fitted on the first 50,000 training images and distorted copies. The last 10,000 and distorted copies were used for selection.

## Verify and rebuild

```sh
python -m pip install numpy sympy
python verify.py            # downloads MNIST, checker and interpreter, runs all 10,000 images
python rebuild.py out.jelly # rebuilds the file from the stored signs
```

[training](training) holds the search code as it was used: `sh setup.sh`, `python sel2.py 23 2 800 240 70000 m23`, `python polish.py`, `python mk3.py s3_m23.pkl,23,2`. The search is time-limited, and its first pass used the two-step shift. A rerun gives a similar network, not the same bytes.

## Credits

Based on the work of Immanuel Starlinger with ChatGPT Codex (461/458 and 383/386 bytes) and with Claude (418 bytes), and their predecessors. This version was developed with Claude.
