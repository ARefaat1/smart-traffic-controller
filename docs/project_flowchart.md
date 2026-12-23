# Smart Traffic Controller — Simple Flowchart

A simple, first-year college (CS-101) flowchart showing how the **Smart Traffic Controller** simulation works from start to finish.

- **Image version (report-ready):** [project_flowchart.png](file:///e:/Downloads/smart-traffic-controller/docs/project_flowchart.png) (`docs/project_flowchart.png`)
- **Interactive version:** Run `py -3.13 gui_app.py` and open the **Project Flowchart** tab.

---

## Flowchart

```mermaid
flowchart TD
    Start(["START"])
    Input[/"Input: Choose Traffic Scenario, Strategy & Total Steps"/]
    Init["Initialize Queues (A, B) and Connecting Road"]
    Payoffs["Calculate 2×2 Payoffs from Current Queues"]
    Choose["A & B Choose Traffic Light Simultaneously (NS or EW)"]
    Arrive["New Random Cars Arrive (Poisson)"]
    Move["Move Cars: Clear Green Lights, Update Queues & Road"]
    IsLearn{"Learning Strategy?"}
    Update["Update Beliefs About Neighbour"]
    MoreSteps{"More Steps Left?"}
    Output[/"Output: Total Exits, Avg Queue, Spillback & Charts"/]
    End(["END"])

    Start --> Input
    Input --> Init
    Init --> Payoffs
    Payoffs --> Choose
    Choose --> Arrive
    Arrive --> Move
    Move --> IsLearn
    IsLearn -- "Yes" --> Update
    Update --> MoreSteps
    IsLearn -- "No" --> MoreSteps
    MoreSteps -- "Yes" --> Payoffs
    MoreSteps -- "No" --> Output
    Output --> End
```

---

## Standard Flowchart Shapes

| Shape | Meaning | Used For |
| :--- | :--- | :--- |
| **Oval** | Start / End | `START` and `END` |
| **Parallelogram** | Input / Output | Choosing settings at the start; showing results & charts at the end |
| **Rectangle** | Process | Initializing queues, calculating payoffs, picking lights, moving cars, updating beliefs |
| **Diamond** | Decision (`Yes` / `No`) | `Learning Strategy?` and `More Steps Left?` |

---

## How to Read It in 30 Seconds

1. **Setup:** Pick a traffic scenario (`Light`, `Heavy`, or `Uneven`), a control strategy, and how many steps to run, then set up the queues at intersections **A** and **B** plus the connecting road.
2. **Repeat for every step:**
   - Calculate the `2×2` payoff table from the current queues.
   - Both intersections choose `NS` or `EW` at the same time.
   - New random cars arrive, green lights move cars, and queues/road update.
   - If the **Learning** strategy is selected, both agents update their belief about what their neighbour usually chooses.
3. **Finish:** Once all steps are done, print and plot the results (network exits, average queue length, spillback, and charts).
