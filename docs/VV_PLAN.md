# 🧭 Verification and validation plan

**Verification** asks: did I build it as specified? **Validation** asks: does it do what the user
needs? The first one compares with a requirement, the second one with the world.

## What the prototype is supposed to do

| | |
|---|---|
| **Task** | count cell nuclei in a fluorescence image and measure their area |
| **User** | somebody in a research laboratory who knows what nuclei look like |
| **Input** | one gray 8-bit image, 64 to 4,096 pixels per side, bright nuclei on a dark background |
| **Output** | a released result with its record, or a stop with the reasons |
| **Not for** | diagnosis, patient decisions, tissue in colour, other cell structures |

## Three sets of images that never mix

| Set | Images | Used for |
|---|---|---|
| Learning | 372 | training the two networks |
| Tuning | 75 | choosing the network, the gate and the drift limit |
| Test | 50 | the final measurement only |

The requirements and their limits were committed before any method had seen a test image. The Git
history shows the order.

## Verification

| Level | Question | How |
|---|---|---|
| The ruler | Is the scoring right? | cases counted by hand, and phantoms with a known answer |
| The parts | Does each part do its job? | automatic tests for input, faults, methods, gate and drift |
| The whole | Are the 13 requirements met? | 1,650 images per method, `scripts/study.py` and `scripts/verify.py` |
| Another computer | Do the numbers come back? | GitHub measures everything again and compares, `scripts/compare.py` |

## Validation, as far as it goes here

The count and the area are compared with human annotations on images that were never used before. That
is a first step only. Real validation needs the intended users, their own microscope and their real
question. This project has none of the three.

## Rules

1. A limit is never moved after the measurement. A test compares the two files.
2. A requirement that is not met stays in the table as not met.
3. No number is typed by hand. A test compares the documents with the stored results.
4. After a change of the model or of the gate, the whole measurement runs again.
