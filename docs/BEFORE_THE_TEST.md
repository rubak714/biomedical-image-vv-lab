# 🔮 What I expect, written before the test

This page was committed before any method had seen the 50 test images. It is not changed afterwards.
The numbers come from the 75 tuning images, and Claude, an AI assistant, wrote the forecast.

| Requirement | Forecast | Why |
|---|---|---|
| REQ-02 F1 at least 0.85 | met | 0.908 on the tuning images |
| REQ-04 count error at most 5% | too close to call | 5.3% on the tuning images |
| REQ-06 stop 90% of the failed results | too close to call | the limit was set to reach exactly 90% |
| REQ-07 refuse at most 10% of the good results | **not met** | the price of REQ-06 was 28% on the tuning images |
| REQ-12 and REQ-13 drift warning | met | 98% warned in time, 1.5% false alarms |

The gate can be safe or comfortable, but not yet both. I keep the safe setting: a refused image costs
another photo, a silent wrong number can cost a conclusion.
