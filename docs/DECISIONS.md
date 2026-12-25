# 🧠 Decisions

Short records: what was decided, what else was possible, and what it costs.

### 1. Real public images instead of drawn ones

Drawn cells are always a little too clean. BBBC038 has real images, human annotations and a CC0
licence. Drawn phantoms are still used, but only to check the ruler, because their truth is exact.
**Price:** the annotations have errors of their own.

### 2. Fix the limits before the test

The requirements were committed first, then the methods were built, then a forecast was committed, then
the test images were opened. **Price:** two limits turned out to pull against each other, and it is
visible that they do.

### 3. Object F1 as the main score, not pixel overlap

Two touching nuclei that melt into one still have almost perfect pixel overlap, but the count is wrong.
F1 counts nuclei. **Price:** it needs an explanation.

### 4. A small U-Net, trained here, instead of a large finished model

Everything about it is known: images, seed, settings and training log. It runs without a graphics card,
and each model file is 1 MB. **Price:** large finished models are probably more accurate.

### 5. Train with spoiled images

On the tuning images the F1 on untouched images went from 0.872 to 0.908, although the training got
harder. **Price:** the network now knows these eight faults better than any other fault.

### 6. A second method that has learned nothing

The gate compares the network with Otsu and watershed. A classical method fails in different ways.
**Price:** where both are blind, the comparison is blind too.

### 7. Trees stored as plain numbers

The gate is made of 300 small decision trees. They are stored as number tables and not as a Python
pickle, because a pickle file can run code when it is opened. **Price:** 15 lines of own code, which one
test checks by hand.

### 8. Withhold the number

A stopped result has no count in its record, only reasons. **Price:** it annoys people when the gate is
wrong, and requirement REQ-07 measures how often that is.
