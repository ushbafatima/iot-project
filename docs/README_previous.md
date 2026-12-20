# Learn to Offload: A Fan Health Monitor with a "Help Ladder"

CS-335 Internet of Things, BESE-14AB, Fall 2026
Instructor: Dr. Fatima Abdullah

| Name | CMS |
|---|---|
| Danish Sohail | 455379 |
| Ushba Fatima | 467212 |
| Anoosheh Arshad | 481792 |
| Ahmed Afzal | 459658 |

## The idea

We're building a small device that watches a **fan** and works out whether it's okay or broken:

| Condition | How we make it happen |
|---|---|
| Off | Fan switched off |
| Normal | Fan running as usual |
| Unbalanced | A coin taped to one blade (small coin = mild, big coin = strong) |
| Rubbing | A paper strip lightly touching the blades |
| Blocked | A card held in front of the fan |
| Loose | The fan not screwed down firmly |

The device has a small computer (an **Arduino Mega**) that makes these guesses by itself. When it isn't sure, it can ask a **laptop** for help. The laptop runs a bigger, smarter model and sends the answer back.

**A simple way to picture it:** a junior doctor handles easy cases alone and calls a senior doctor only for confusing ones. That way the senior isn't called for everything, which saves time and effort, but hard cases still get a good answer.

**Real-world use:** factories use this kind of monitoring to catch broken machines early, before they fail. This is called "predictive maintenance".

## What's new: the help ladder

The usual approach has only two choices: the device decides by itself, or it asks a bigger computer. That's already been published, so we added a middle step.

The device has **three steps**, from cheapest to most expensive:

1. **Step 1: feel the vibration** (motion sensor on the fan). This is always on and uses almost no power. If the device is sure, it stops here.
2. **Step 2: listen to the fan** (sound sensor). The sound sensor stays **off** and turns on only when the device is unsure. Some faults are hard to feel but easy to hear, like rubbing, which makes a scratchy, ticking sound. If the device is now sure, it stops here.
3. **Step 3: ask the laptop.** Sending messages uses the most power, so this is the last resort.

Using the doctor example, the junior doctor first **listens with a stethoscope** before calling the senior doctor.

The sound sensor **doesn't record audio**. It only measures a few numbers, like how loud the sound is and how quickly it changes. Nothing is saved.

### Why this counts as new

- **Fan and motor fault detection on small devices:** done many times before.
- **A vibration device that asks a bigger computer only when unsure:** done in a recent paper on car parts.
- **Turning on an extra sensor only when unsure:** done for wearables (Viveka), not for machines.
- **Combining both into one ladder** (vibration, then sound only when unsure, then the laptop), tested on real hardware with real power measurements: **we found no work doing this.**

It's a new combination of known ideas.

## What we want to prove

We'll compare 4 versions on the same hardware and the same data:

| Version | How it works |
|---|---|
| Device only | The device always decides by itself, using vibration only |
| Laptop only | The device always asks the laptop |
| Two steps | Vibration, then the laptop (the known approach) |
| **Help ladder** | Vibration, then sound, then the laptop (our new idea) |

For each version, we measure:

| What | How we measure it | Goal |
|---|---|---|
| Accuracy | How often the guess is right, tested on a fan the models never saw (see below) | Help ladder within 2% of laptop only |
| How often it asks the laptop | Share of guesses sent to the laptop | Under 30%, and less than the two-step version |
| How often it listens | Share of guesses where the sound sensor was turned on | As low as possible |
| Power use | Measured with the INA219 power meter | Help ladder uses the least power while staying accurate |
| Data sent | Bytes sent, compared to sending all raw sensor readings | At least 80% less data |
| Speed | Time to make each guess (ms) | Most guesses made on the device, quickly |
| Wrong alarms | How often the device warns about a fault that isn't there | Fewer than device only |
| Memory | How much of the Arduino's memory the models use | Fits with room to spare |

### The fair test: 2 fans

We use **2 different fans** (80 mm and 120 mm). We teach the models using fan 1 and test them on **fan 2**, which they've never seen.

If we trained and tested on the same fan, the models could memorise that fan's quirks and look better than they are. Like a student who memorises one practice paper, they'd get 100% on it but fail a new one.

To make the test realistic, we also record at **different fan speeds**, include **mild faults** (small coin, light paper touch), and add **background noise**, so some cases are genuinely confusing.

## How it works

```
Motion sensor feels the fan's vibration
        |
        v
Arduino makes a guess ----- sure? ---> act (LED / buzzer)
        |
     not sure
        v
Turn on the sound sensor, guess again ----- sure? ---> act
        |
     not sure
        v
Send a short summary to the laptop
        |
        v
Laptop's big model guesses, sends the answer back ---> act
        |
        v
Laptop shows everything on a live dashboard
```

The device sends only a **short summary** (a few numbers like average shake and loudness), not all the raw sensor readings. This keeps the data small.

**LEDs:** green = decided alone, blue = listened or asked the laptop, red = fault found (the buzzer also beeps).

## Project phases

### Before the hardware arrives

| Phase | What we do | Done when |
|---|---|---|
| **0. Get ready** | Get the instructor's approval for the fan monitor, set up GitHub, install the software | The instructor agrees and the software runs |
| **1. Practise with a phone** | Use the free **phyphox** app (records motion and sound together). Put the phone on a home fan and record off, low speed, high speed, blocked (card in front of the guard), wobbly (one side of the base on a thin book), plus background noise | We have a few labelled recordings of each condition |
| **2. Test the ladder on the laptop** | Using the phone data: cut it into short pieces, calculate simple numbers, train the 3 models, compare the 4 versions. A practice run, so the code is ready when real data arrives | We have a first practice graph |
| **3. Laptop side with a fake device** | Set up MQTT, write a fake device in Python, write the laptop helper, build the dashboard | The fake device and the laptop talk, and the dashboard updates live |
| **4. Arduino code in Wokwi** | Write the ladder steps, LEDs and buzzer in the Wokwi simulator. Wokwi has no sound sensor, so a knob (potentiometer) pretends to be the sound level | The code runs and the ladder steps light up correctly |
| **5. Start the report** | Write related work and why our idea is new, and plan the tests | The first sections are drafted |

### After the hardware arrives

| Phase | What we do | Done when |
|---|---|---|
| **6. Connect the sensors** | Connect the motion and sound sensors to the Arduino and fix the motion sensor onto the fan | Vibration and sound numbers show on the laptop |
| **7. Record real data** | Record every fan condition on both fans, at different speeds and with background noise | Labelled recordings for every condition on both fans |
| **8. Train the real models (decision point)** | Train on fan 1, test on fan 2, compare the ladder with the two-step version. **If the ladder doesn't help, change things here** (for example harder faults), before building more | The first real graph shows whether the ladder works |
| **9. Device decides by itself** | Put the small model on the Arduino with LEDs and buzzer | The device names the fan's condition live |
| **10. Device asks the laptop** | Connect the device to the laptop (Bluetooth or Wi-Fi, see Hardware). This is the **two-step version, our safety net**: if anything later fails, this alone is a working project | The two-step version works from start to finish |
| **11. Add the help ladder** | Keep the sound sensor off and turn it on only when the device is unsure | The full three-step ladder works live |
| **12. Measure and compare** | Test all 4 versions and measure accuracy, listening, asking, data, speed, power and memory | We have the final graphs and table |
| **13. Finish** | Polish the dashboard, write the report, record a backup demo video, prepare the presentation | Ready to present |
| **Extra** (if time is left) | The laptop "teaches" the device: its answers are used to improve the small model, so it asks for help less often over time | The device asks less after retraining |

### Splitting the work before the hardware arrives

| Person | Phases |
|---|---|
| 1 | Phases 1 and 2: phone data and the ladder test |
| 2 | Phase 3: MQTT, fake device, laptop helper |
| 3 | Phase 3: dashboard |
| 4 | Phase 4: Wokwi code. Phase 5: report |

## Demo plan

1. The fan runs. The device says "normal" with a **green LED**.
2. Tape a coin to a blade live. The device says "unbalanced", the **red LED** lights and the buzzer beeps.
3. Make a confusing case (a very light paper touch). The device listens or asks the laptop, with a **blue LED**, and the dashboard shows which step was used.
4. The dashboard shows live counts, like "decided alone: 80%, listened: 12%, asked laptop: 8%".
5. Show the final graphs comparing the 4 versions.

Keep a **backup demo video** in case something breaks on the day.

## Hardware needed

### Already have

| Part | What it does |
|---|---|
| **Arduino Mega** | The brain: reads the sensors and makes guesses |
| **USB cable for the Mega** (the square "printer cable" type) | Connects the Mega to the laptop to upload code |
| **Laptop** | Runs the big model and the dashboard |

### Sensors

| Part | Qty | What it does |
|---|---|---|
| **MPU6050** (GY-521 board) | 1 | Feels the fan's vibration (step 1) |
| **MAX4466 sound sensor** | 1 | Listens to the fan only when unsure (step 2). Not the KY-038, which isn't good at measuring sound properly |
| **INA219** power meter | 1 | Measures how much power the Arduino uses, to prove the ladder saves power |

### Talking to the laptop (decide before Phase 10)

Pick **one**. The laptop side is the same either way, so this doesn't affect Phases 0 to 9.

| Option | Parts | Notes |
|---|---|---|
| **Bluetooth** | HC-05 module + one 1kΩ and one 2kΩ resistor | Cheaper and simple. The resistors protect the HC-05 from the Arduino's higher voltage |
| **Wi-Fi** | ESP8266 (NodeMCU) + logic level converter | Sends MQTT messages directly over Wi-Fi |

### The fans

| Part | Qty | What it does |
|---|---|---|
| **12V DC fan, 80 mm** | 1 | Fan 1 |
| **12V DC fan, 120 mm** | 1 | Fan 2, for the fair test |
| **12V power adapter** (at least 1A) | 1 | Runs the fans. An old router charger may work if its label says 12V |
| **DC barrel jack to screw terminal adapter** | 1 | Connects the fan's wires to the adapter without cutting anything |
| **Small wooden board + screws** | 1 | Holds the fan still |

**Safety:** only use small 12V fans. **Never use a fan that plugs into the wall (230V).**

### Alerts and labelling

| Part | Qty | What it does |
|---|---|---|
| **Active buzzer** | 1 | Beeps when the fan has a problem |
| **LEDs** (red, green, blue) | 3 | Show what the device is doing |
| **220Ω resistors** | 3 | One for each LED |
| **Push buttons** | 2 | Mark the start and end of each recording |

### Power and building

| Part | Qty | What it does |
|---|---|---|
| **Power bank** | 1 | Runs the Arduino during the power tests |
| **Breadboard** | 1 | Connects everything without soldering |
| **Jumper wires** (male-male, male-female) | 1 pack each | To connect the parts |
| **Double-sided tape** | 1 | Sticks the motion sensor to the fan frame |

### For making faults (free)

Coins (small and big), a paper strip, a piece of card.

### Optional

| Part | Why |
|---|---|
| **12V fan speed controller** (small knob board) | Run the fans at different speeds, for more realistic data |
| **Spare MPU6050** | Cheap and breaks easily |

Check the university lab first, since it may already have many of these parts.

## Project folders

| Folder | What's in it |
|---|---|
| [device/](device/) | Arduino code: sensors, small models, help ladder, LEDs and buzzer |
| [laptop/](laptop/) | MQTT, fake device, laptop helper, dashboard |
| [ml/](ml/) | Training the models and comparing the 4 versions |
| [docs/](docs/) | Report, pictures, wiring diagrams, results graphs |
| `data/` | Recordings. Kept on your own laptop only, not uploaded to GitHub |

## Software

- **Arduino IDE:** to program the Arduino
- **Wokwi:** to test Arduino code in a simulator before the hardware arrives
- **phyphox** (phone app): to record practice data
- **Python, scikit-learn:** to train the models
- **emlearn:** to turn the small model into code that runs on the Arduino
- **Mosquitto (MQTT):** for messages between the device and the laptop
- **Node-RED or Grafana:** for the live dashboard

## Related work

Check these papers yourself before citing them.

**Closest to our project:**
- [Confidence-Aware TinyML Orchestration for Vibration-Based Predictive Maintenance in Automotive Powertrains](https://www.researchsquare.com/article/rs-8826286/v1): a vibration device that asks the cloud only when unsure (the two-step version). Not yet peer-reviewed.
- [Viveka: Context-Aware Sensing for Energy Efficiency in Smart Wearables](https://arxiv.org/pdf/2608.05572): turns on extra sensors only when unsure, for wearables.

**Fan and motor fault detection on small devices:**
- [IoT device for detecting abnormal vibrations in motors using TinyML](https://www.researchgate.net/publication/390845745_IoT_device_for_detecting_abnormal_vibrations_in_motors_using_TinyML)
- [TinyML Enabled Real-Time Bearing Fault Classification in Motors Using Vibration Signals](https://dl.acm.org/doi/10.1145/3716368.3735272)
- [TinyML Motor Fault Detection (GitHub)](https://github.com/Shaurya-singh21/TinyML-Motor-Fault-Detection-Predictive-Maintenance)
- [Low-cost MEMS accelerometer and microphone condition monitoring sensor](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC11004642/)

**Deciding when to ask a bigger computer:**
- [ConfSched: Confidence-Threshold Routing for Efficient Edge-Cloud Activity Recognition](https://www.scirp.org/journal/paperinformation?paperid=151537)
- [Seeker: Synergizing Mobile and Energy Harvesting Wearable Sensors for HAR](https://arxiv.org/html/2204.13106.pdf)
- [Learning to Cascade: Confidence Calibration for Cascade Inference Systems](https://arxiv.org/pdf/2104.09286)
