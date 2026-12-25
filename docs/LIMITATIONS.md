# 🚧 Limits and next steps

## What the results do not show

| Limit | Why it matters |
|---|---|
| The eight faults are computed, not photographed | a real lens blurs differently in every corner |
| Each fault comes alone | a weak lamp and a bad focus on the same day were not tested |
| 50 test images, in 33 related versions | the 1,650 results are not 1,650 independent proofs |
| Training and test images come from the same collection | the split is by image, not by laboratory, so a new laboratory can be harder |
| One annotation per image | the difference between two people is not known here. In the first test image, the annotation marks tiny dots where hardly anything is visible, and leaves out a bright spot |
| 8-bit images only | many microscopes store 12 or 16 bits |
| The gate learned from the same eight faults that test it | with blur hidden from its training, it stopped 30% of the failed blurred results instead of 94% |
| The lamp simulation draws images again and again | it is a test of the control chart, not a study of lamps |

## Next steps, in this order

1. Test with images from another laboratory, for example another set of the Broad collection.
2. Combine two faults.
3. Let two people annotate ten images and compare them with each other.
4. Give the gate a sign for "I have never seen anything like this".
5. Support 16-bit images without losing brightness steps.
