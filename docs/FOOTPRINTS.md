# 👣 Rubaiya's Engineering Footprints

A finished project shows the answer. This page shows the way there: the questions, the wrong turns and
the surprises. Every number comes from a file in this repository.

> [!NOTE]
> Where it says "I", it was my decision or my request. Claude, an AI assistant, built the lab, ran the
> experiments and wrote this page from the records. My own runs are in the
> [learning journal](LEARNING_JOURNAL.md).

| | |
|---|---|
| 🌱 [Curiosity Before Code](#-curiosity-before-code) | ⚠️ [What Could Possibly Go Wrong?](#%EF%B8%8F-what-could-possibly-go-wrong) |
| 🏛️ [The Failure Museum](#%EF%B8%8F-the-failure-museum) | 📉 [When the Data Disagrees With My Expectations](#-when-the-data-disagrees-with-my-expectations) |
| ⚖️ [The Price of Safety](#-the-price-of-safety) | 🛤️ [From Research Question to Engineering Solution](#%EF%B8%8F-from-research-question-to-engineering-solution) |
| 💬 [Claude Suggested, Rubaiya Questioned](#-claude-suggested-rubaiya-questioned) | 🏥 [If This Were a Real Medical Device](#-if-this-were-a-real-medical-device) |

## 🌱 Curiosity Before Code

I asked for experiments with bad images, not only for a good score. Four questions, four answers:

| Question | Tempting answer | What the experiment said |
|---|---|---|
| Is a network that is good on good images also good on bad ones? | mostly | no. With clean training it falls from 0.87 to 0.35 when only 30 photons arrive per bright pixel. Plain Otsu with watershed stays at 0.82 |
| Does it help to train with spoiled images? | yes, but it costs accuracy on good ones | it helped on both: [0.872 to 0.908](../results/tuning.csv) on untouched tuning images |
| Can the image alone tell whether the result is wrong? | grainy means wrong | no. [Image signs alone refuse 50% of the good results](../results/tuning.json), all 19 signs together 28% |
| Does a gate recognise a fault that it has never met? | it should see that something is odd | often, but not for blur: [30% instead of 94%](../results/tuning.json) |

The last answer is the most important one in this repository. A blurred image looks calm and smooth. No
noise, no dust, nothing to complain about. The gate had to be taught that calm can be wrong.

## ⚠️ What Could Possibly Go Wrong?

17 things, and they are [written down with ratings](FMEA.md). The one with the highest number is not
noise or blur. It is a new kind of image that gets a confident wrong answer, because nothing here proves
that it would be noticed.

## 🏛️ The Failure Museum

Real exhibits. Nothing here was staged.

| Exhibit | The idea | What happened | What was learned |
|---|---|---|---|
| 🚧 **The gate nobody would use** | ten signs and one simple formula | it stopped 93% of the failed results, and [59% of the good ones](../results/tuning_first_gate.json) | people switch off an alarm that rings all day. The formula was replaced |
| 👀 **Five looks, nothing new** | look at each image five times: mirrored, smaller, larger, and with the other network | [29% good results refused instead of 28%](../results/second_looks.json), for five times the work | a network that is wrong is often wrong every time |
| 🔪 **The too perfect disc** | check the area with drawn discs | the network made them [41% too small](../results/sharp_edges.json) | the drawing had razor-sharp edges, and no microscope has them |
| 🎭 **The test that could not see** | a test that overexposure changes the image | it failed, because a drawing with two gray values looks the same when it is overexposed | a test object must be able to show the fault |
| 🔦 **The obvious explanation** | "the network misses bright nuclei", because one picture shows it | [all 2,460 nuclei were checked](../results/missed_nuclei.json): dim ones are missed most often, 32%, and most missed nuclei were seen but joined or badly outlined | one picture is an idea, not evidence |
| 🗣️ **The right stop with the wrong words** | the gate explains itself | it stopped a blurred image and said "the image is grainy". The value was unusually **low**, not high | all tests were green. The mistake was found by looking at the dashboard picture |

### The case of the perfect disc

The count was right, all 12 discs, every time. Only the area was wrong, by almost half. The experiment
softened the edge step by step:

| Softening of the edge, in pixels | Network, area error | Second method, area error | Released by the gate |
|---|---|---|---|
| 0, razor sharp | -40.6% | 0.0% | 0 of 20 |
| 0.5 | -27.3% | 0.0% | 0 of 20 |
| 1.0 | -2.4% | 0.0% | 20 of 20 |
| 1.5 | +2.5% | +1.0% | 20 of 20 |
| 2.0 | +11.5% | +2.0% | 20 of 20 |

Two findings in one table. The gate noticed something that it had never been trained for, because the
second method disagreed. And the last line is uncomfortable: 11.5% too much area, and all 20 were
released. The requirement stays **not met**.

## 📉 When the Data Disagrees With My Expectations

The [forecast](BEFORE_THE_TEST.md) was committed before the test images were opened.

| Requirement | Forecast | What came out |
|---|---|---|
| REQ-02 nuclei found | met | met, 0.899 |
| REQ-04 count error at most 5% | too close to call | not met, 5.4% |
| REQ-06 stop 90% of the failed results | too close to call | not met, 87.5% |
| REQ-07 refuse at most 10% of the good ones | not met | not met, 30.5% |
| REQ-12 lamp warning in time | met | met, 100% |
| REQ-13 at most 5% false lamp warnings | **met** | **not met, 7.8%** |

The last line is the real surprise. On the tuning images only 1.5% of the stable runs had a false
warning. The limit was chosen as the best of six on exactly those images, so it looked better than it
was. That is why the test images must stay closed until the end.

REQ-10, the drawn discs, is missing in the forecast. Nobody expected a problem there.

## ⚖️ The Price of Safety

How many good results does it cost to stop more of the bad ones? Measured on the tuning images:

| Failed results stopped | Good results refused |
|---|---|
| 70% | 6% |
| 80% | 10% |
| 85% | 16% |
| **90%, chosen** | **28%** |
| 95% | 68% |
| 99% | 92% |

After 90% the price explodes. "Just make it safer" is not a setting. It needs a better sign, and that is
the most useful next piece of work.

## 🛤️ From Research Question to Engineering Solution

```mermaid
flowchart LR
  A["🔬 Research<br/>Can a program find nuclei?"] --> B["📏 Engineering<br/>How good must it be, and who says so?"]
  B --> C["💥 Stress<br/>What if the image is bad?"]
  C --> D["🚦 Control<br/>Who notices a wrong result?"]
  D --> E["🔗 Proof<br/>Can somebody else check it?"]
  classDef a fill:#EDE9FE,stroke:#7C3AED,color:#111827
  classDef b fill:#DBEAFE,stroke:#2563EB,color:#111827
  classDef c fill:#FEF3C7,stroke:#D97706,color:#111827
  classDef d fill:#FCE7F3,stroke:#DB2777,color:#111827
  classDef e fill:#DCFCE7,stroke:#16A34A,color:#111827
  class A a
  class B b
  class C c
  class D d
  class E e
```

A research prototype can stop after the first box. A product cannot.

## 💬 Claude Suggested, Rubaiya Questioned

This project is young, so this list is short, and it only holds what really happened.

| What I asked for before the first line of code | What it changed |
|---|---|
| Show unsuccessful experiments next to successful ones | the Failure Museum exists, with stored numbers |
| Set measurable acceptance criteria | 13 limits were committed before the test |
| Put noise and image faults in on purpose | the weakness of the first network became visible |
| Never invent results, experience or history | five failed requirements are shown, and my learning journal is still empty |
| Say what clinical use would need | the next section |

Still open: my own questions about the code. They get a line here when I have asked them.

## 🏥 If This Were a Real Medical Device

It is not, and this list shows the distance. It is an orientation from public sources, not regulatory
advice.

| | Missing step | Why it matters | Where to look |
|---|---|---|---|
| 1 | A precise intended purpose, and a decision whether it is a medical device at all | everything else depends on it, also the risk class | EU MDR 2017/745, Article 2 and Annex VIII |
| 2 | A quality management system | one careful person is not a system | ISO 13485 |
| 3 | A risk file about harm to patients, with clinical experts | this FMEA rates wrong numbers, not injured people | ISO 14971 |
| 4 | A software life cycle with planned maintenance | who fixes a defect in year five? | IEC 62304 with amendment 1 of 2015. A second edition is being prepared |
| 5 | Usability tests with real users | a warning that is misunderstood does not protect | IEC 62366-1 |
| 6 | Clinical evaluation with suitable data | public images from a competition are not enough | EU MDR, Article 61 and Annex XIV |
| 7 | Watching the product after its release | cameras, stains and people change | EU MDR, Articles 83 to 86 |

What I would keep from this lab: limits before tests, a second independent method, and a system that is
allowed to say "I do not know".
