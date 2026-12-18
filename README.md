# chargen

**Turn one illustration into a trained character LoRA, using your local ComfyUI.**

![Python 3.13](https://img.shields.io/badge/python-3.13-3776AB?logo=python&logoColor=white)
![uv](https://img.shields.io/badge/packaged%20with-uv-DE5FE9)
![ComfyUI 0.46+](https://img.shields.io/badge/ComfyUI-0.46%2B-222)
![Windows](https://img.shields.io/badge/platform-Windows-0078D6?logo=windows&logoColor=white)
![Backends](https://img.shields.io/badge/LoRA-MOSS--Image%20%7C%20Anima-6E56CF)

chargen takes **one illustrated character image** and turns it into a **character sheet**, a **captioned LoRA
dataset** and a **trained LoRA**. ComfyUI does the GPU work. The LoRA is trained for **MOSS-Image** (the default) or
[Anima](https://huggingface.co/circlestone-labs/Anima). Every step stops for your review in a local web UI.

```mermaid
flowchart LR
    A[Illustration] --> B[Analyze]
    B --> C[Character sheet<br/><i>you approve</i>]
    C --> D[Shot list]
    D --> E[Generate]
    E --> F[Review gallery<br/><i>you pick</i>]
    F --> G[Captions<br/>tags + natural language]
    G --> H[kohya dataset]
    H --> I[Train + test grid]
```

## Contents

- [Features](#features)
- [Quick start](#quick-start)
- [Requirements](#requirements)
- [Guide](#guide)
  - [Character workflow](#character-workflow)
  - [Datasets](#datasets)
  - [Concept LoRAs](#concept-loras)
  - [Translating an old LoRA](#translating-an-old-lora)
  - [Scenes](#scenes)
  - [Character designer](#character-designer)
  - [Correcting the tagger](#correcting-the-tagger)
  - [Does the plan suit the LoRA?](#does-the-plan-suit-the-lora)
  - [Content rating](#content-rating)
- [Training](#training)
- [Publishing to Civitai](#publishing-to-civitai)
- [Reference](#reference)
- [Development](#development)

## Features

| | |
|---|---|
| 🎨 **Character LoRAs** | One illustration → a 6-panel character sheet → a planned, reviewed and captioned dataset → a trained LoRA. |
| 👗 **Concept LoRAs** | An outfit or an action (including 2–3-person interactions and POV shots) from 1–5 reference images. See [Concept LoRAs](#concept-loras). |
| 📥 **Dataset import** | Bring your own images; chargen generates only what is missing. See [Datasets](#datasets). |
| 🔁 **LoRA translation** | Carry an old Illustrious/SDXL LoRA over to MOSS-Image or Anima. See [Translating an old LoRA](#translating-an-old-lora). |
| 🧑‍🤝‍🧑 **Scenes** | Two or three trained characters in one image, each LoRA applied only inside its person's box. See [Scenes](#scenes). |
| 💬 **Character designer** | No illustration yet? Design one in a chat, using the LoRAs you already have. See [Character designer](#character-designer). |
| 🧠 **Local AI** | Qwen4 in Basalt analyzes images, writes captions, gives second opinions and checks the shot plan. See [The AI](#the-ai-qwen4-in-basalt). |
| 🚀 **Civitai** | Prepares the upload and, if you want, creates a private draft. See [Publishing to Civitai](#publishing-to-civitai). |

The numbers in the notes below (*Known limits* and the like) come from real test runs on the GPU during development.

## Quick start

```bash
uv sync
uv run chargen validate      # checks workflows/*.json against the running ComfyUI: should print OK
uv run chargen serve         # web UI on http://127.0.0.1:7860
uv run chargen setup-training   # once, before your first training
```

`validate` lists anything that is missing: custom nodes, model files, required node titles, the wiring of the
reference images, and Basalt with its model. The ControlNet, Depth Anything 3 and their nodes are only checked when a
project uses depth-guided panels.

## Requirements

### Core

- **Windows**, **Python 3.13** and [**uv**](https://docs.astral.sh/uv/).
- A running **ComfyUI 0.46+**, by default at `http://127.0.0.1:8188`. chargen was developed with ComfyUI Desktop and
  32 GB of VRAM.
- **Qwen-Image-2.1** models in ComfyUI's `models/` folders:

  ```bash
  hf download Comfy-Org/Qwen-Image-2.1 \
    diffusion_models/qwen_image_2.1_int8_convrot.safetensors \
    diffusion_models/qwen_image_2.1_turbo_int8_convrot.safetensors \
    text_encoders/qwen3vl_8b_int8_convrot.safetensors \
    vae/qwen_image_2.1_vae_bf16.safetensors \
    --local-dir "<ComfyUI>/models"
  ```

- The **WD14 tagger** custom node, [pythongosssss/ComfyUI-WD14-Tagger](https://github.com/pythongosssss/ComfyUI-WD14-Tagger),
  in the custom nodes folder of the ComfyUI instance that is actually running. Restart ComfyUI after installing it. It
  downloads `wd-eva02-large-tagger-v3` on its first run; you can also put `wd-eva02-large-tagger-v3.onnx` and its
  `.csv` into the node's `models/` folder yourself.
- **Basalt** ([jesdga95/basalt](https://github.com/jesdga95/basalt)) with the pack `Qwen4-35B-A3B-NVFP4.basalt`, for
  everything the AI reads or writes: analysis, captions, second opinions, corrections and the plan check. Without it
  chargen still renders and tags. See [The AI](#the-ai-qwen4-in-basalt).

> [!IMPORTANT]
> **Keep ComfyUI's default cache.** Every render is followed by a quick tagger pass, which drives the plan-mismatch
> warnings. With `--cache-classic` or `--high-ram`, ComfyUI reloads about 17 GB of image models after every tagger run.

### Per feature

| Feature | Needs |
|---|---|
| **Training / testing on MOSS-Image** (default) | A MOSS-Image diffusion model in `models/diffusion_models/` (`hassakuMoss2.safetensors`, the anime fine-tune the defaults were tuned on, or MOSS-Image Base / SFT), `models/text_encoders/qwen3.5_9b_int8_convrot.safetensors`, `models/vae/flux2-vae.safetensors` |
| **Training / testing on Anima** | An Anima base (e.g. `anima-base-v1.0.safetensors`), Qwen3-0.6B, the Qwen-Image VAE |
| **Scenes** | The [csywtf/comfyui-moss-image-fancy-bbox](https://github.com/csywtf/comfyui-moss-image-fancy-bbox) custom node at commit `c4d74f6` (the version chargen was built and checked against), then `uv run chargen discover-layout` |
| **Depth-guided panels** | Qwen-Image-2.1 Fun ControlNet-Union (7.5 GB) in `models/model_patches/` and Depth Anything 3 mono large in `models/geometry_estimation/` (commands below) |
| **LoRA translation** | At least one Illustrious or SDXL checkpoint |
| **Character designer** | An SDXL checkpoint for Illustrious or the Anima base model, plus Basalt; optionally [LoRA Manager](https://github.com/willmiao/ComfyUI-Lora-Manager) |

<details>
<summary>Install commands for scenes and depth-guided panels</summary>

Scenes:

```bash
cd "<ComfyUI>/custom_nodes"
git clone https://github.com/csywtf/comfyui-moss-image-fancy-bbox
cd comfyui-moss-image-fancy-bbox && git checkout c4d74f6
# restart ComfyUI, then:
uv run chargen discover-layout
```

Depth-guided panels:

```bash
hf download alibaba-pai/Qwen-Image-2.1-Fun-Controlnet-Union \
  Qwen-Image-2.1-Fun-Controlnet-Union.safetensors --local-dir "<ComfyUI>/models/model_patches"
hf download Comfy-Org/Depth-Anything-3 \
  geometry_estimation/depth_anything_3_mono_large.safetensors --local-dir "<ComfyUI>/models"
```

</details>

> [!NOTE]
> **Licences.** The Anima weights are non-commercial, and Qwen-Image-2.1 and its Fun ControlNet use the Qwen Research
> License. Check them before any commercial use.

---

## Guide

### Character workflow

Start the UI with `uv run chargen serve` and open <http://127.0.0.1:7860>.

1. **Projects** — upload the illustration. Analysis (WD tagger + Qwen4) starts right away.
2. **Bible** — check the description, the tags per category and the **trigger word**, then choose the run options:
   outfit fixed or varied, style locked or varied, number of shots and seed, and caption format.
   *Identity* tags are always left out of captions, so the trigger learns them. *Outfit* and *style* tags are left
   out unless that axis is varied.
3. **Sheet** — approve one candidate for each of the 6 panels: front, three-quarter, side, back and two face
   close-ups. The other panels start once the front is approved. Each panel can be regenerated with notes or your own
   prompt, or replaced by an upload. ⚠ marks a candidate whose tagger reading contradicts what was asked for.
4. **Shot list** — an editable plan, sampled so every framing, angle, pose, expression and background gets a fair
   share. Edit it, then **Generate**. There are 27 poses (standing, seated, kneeling and floor poses, reaches and
   leans), each with a stick-figure reference and planned only at the angles and framings it reads from, plus
   gestures (v sign, selfie, hand on cheek) for portraits and close-ups.
5. **Review** — pick one candidate per shot. With the pointer over a row: <kbd>1</kbd>/<kbd>2</kbd> pick,
   <kbd>r</kbd> regenerates, <kbd>x</kbd> rejects. Mismatch warnings appear under the candidates. The coverage panel
   shows what is thin, and **+1** adds a fill-in shot.
6. **Dataset** — all approved images on one page, with a meter of what the dataset still lacks, plus **Top up** and
   **Train** (see [Datasets](#datasets)). Optional: you can go straight on to captions.
7. **Captions** — generated for the approved images. Edit them, use bulk add / remove / replace, then
   **Export dataset**.
8. **Test** — pick the **base model** to train on (its backend sets the training defaults) and **Train** (see
   [Training](#training)). The page shows progress and the end of the log; **cancel** stops it. **Render grid** then
   compares every saved epoch on the same prompts and seeds.

#### The test grid

The rows are suggested from the bible: a baseline, the pose and place the dataset used least, upper body at night, an
outfit swap, a style swap, and the same prompt again **without** the trigger, which must not look like the character.
You can edit the prompts, pick another base model of the same backend to see how the LoRA carries over, or change the
LoRA strength; only rows whose settings changed are rendered again.

Each epoch column has a strength field and a **use this epoch** button. The chosen epoch is what [scenes](#scenes)
render with; its column shows *in use*, and the project gets a **LoRA ready** badge. A new training keeps the choice
but marks it as from an older training: choose again once you have compared the new epochs.

#### Queue

Jobs run one at a time. The *running* and *N queued* pills in the status bar open the **Queue** page, which lists the
running job and the queued ones by project.

- **Cancel** drops a queued job: its candidate or test image is marked *cancelled* (generate it again any time), a
  caption goes back to not queued, an analysis offers a retry.
- **Stop** ends the running job: its prompt is cancelled in ComfyUI (only that prompt, never other ComfyUI work) and a
  running training is killed.
- **Cancel all for &lt;project&gt;** and **Cancel everything** do what they say.

#### Deleting a project

**Delete project…** sits at the bottom of the bible page (or on the card of a project whose `project.json` cannot be
read). The confirmation page lists what goes and which concept projects cast the character; type the name to confirm.
The project's jobs are cancelled, then its folder and its LoRA links in ComfyUI's `loras/chargen/<name>/` are removed
for good. No restart is needed. The `chargen_<name>_*` uploads in ComfyUI's input folder stay.

#### Access from another device (LAN / VPN)

Run `uv run chargen serve --host <this PC's LAN IP>`, then open `http://<LAN IP>:7860`.

> [!WARNING]
> The UI has **no login**: anyone who can reach it can start GPU jobs. Keep it inside your LAN or VPN and never
> port-forward it to the internet.

On a network marked *Public*, Windows Firewall only lets the connection through if the Python interpreter that runs
chargen has an inbound allow rule. That is `.venv`'s base Python;
`uv run python -c "import sys; print(sys._base_executable)"` prints its path.

#### Headless run

For testing the pipeline. It auto-approves the first candidate at every step:

```bash
uv run chargen spike --input path/to/character.png --name test1 --shots 5
```

---

### Datasets

There are three ways to a dataset, and all of them end on the **Dataset** page:

| Source | What happens |
|---|---|
| **From images** | One illustration of a character, or 1–5 references of a concept. chargen generates everything. |
| **Import a dataset** | Images you already have (up to 300 per upload). They count as approved right away; chargen only generates similar ones if there are too few. |
| **Translate a LoRA** | An old Illustrious or SDXL LoRA draws the images. See [Translating an old LoRA](#translating-an-old-lora). |

#### Importing

On the new-project card choose **import a dataset** and the kind (character, outfit or action), then drop the images.
Exact duplicates and non-images are skipped and named; images larger than 2048 px are shrunk. The tagger reads every
image, and chargen picks the references the edits copy from: up to 3 for a character (different views where it can),
up to 5 for a concept. Check the bible, then continue:

- A **character** goes straight to the Dataset page. There is no sheet: the edits copy the reference images.
- An **outfit** or **action** still goes through the sheet, like any other concept.

#### The meter

The meter counts approved images against a target (30 for a character, 40 for a concept) plus rules for what they
must show:

| | back view | side view | full body | face close-up | scene background |
|---|---|---|---|---|---|
| character | 3 | 3 | 5 | 3 | 5 |
| concept | 3 | – | 5 | – | 5 |

The dataset is **full** when the count and every rule are met; a rule the project has no shots for never blocks it.
Change the numbers under **target**. The rules use the tagger's reading of each image, which is loose about framing
(a close-up may read as upper body), so a rule can stay short although the images look fine.

#### Top up and train

- **Top up** plans the missing shots (about half as many again as needed, because review rejects some) and generates
  them. They wait on the **Review** page; only the ones you pick count. After 3 top-ups in a row that did not fill the
  dataset, the button becomes **Top up anyway**: check the review page first, the edits may be failing.
- **Train** captions what has no caption yet, exports and trains, in one job, on the base model chosen on the Test
  page. With **train when full** (under *target*, off by default) this starts by itself once the dataset is full.

#### On the page

- **remove** rejects a generated image (the review page can bring it back). An imported image is deleted for good; one
  that is a reference has to be unchecked as a reference first.
- **reference** checkboxes choose which imported images the edits copy. For a concept they are fixed once its sheet
  has been drawn.
- **Add images** adds more imported images at any time.
- On the review page, ⚠ *near-copy of imported image i003* marks a generated image that is almost the same picture as
  an imported one, which would only give that image double weight. It is a hint; nothing is rejected for you, and a
  cropped copy is not noticed.

#### Limits

- Without a back view among the references, the character's back is invented. Check the first ones closely.
- Top-up shots use the bible's outfit and style; alternate outfits and styles are not planned.
- With the outfit *fixed*, imported images showing different outfits are all learned under the one trigger.

---

### Concept LoRAs

Pick **outfit** or **action** on the new-project card and upload 1–5 reference images of the concept: the same outfit
on different people, or the same action (one to three people) from different sides. The flow is the same as for a
character, with these differences:

- **Bible.** Each reference is tagged and described. With two or more references, the tags most of them share are
  preselected as **concept tags**; with one outfit reference, the garment tags. A single action reference starts with
  none: click the action's tags among the **also seen** chips. The concept tags are what the trigger absorbs, so check
  them. An optional **setting** (e.g. "at a bar counter") keeps an action in its place: shots vary the light there
  instead of using random backgrounds.
- **Mannequin sheet.** The sheet shows the concept on plain, featureless grey **mannequins**: front, side and back for
  an outfit; front, three-quarter and side for a one-person action (the other views are drawn by turning the camera
  around the approved front; interactions differ, see below). Shots only ever see these approved panels, never your
  references, so the people in the references (faces, bodies, anything else) cannot reach the dataset. Since a tight
  outfit takes the shape of its mannequin, an outfit for both women and men also gets a **male mannequin** per view,
  drawn from the approved female view; men's shots copy those. ⚠ flags a side or back panel facing the wrong way. For
  concepts that break the mannequins, see [Mannequin options](#mannequin-options).
- **People.** **Who** picks women, men or both. Each shot draws its people at random from the **subject pool** on the
  bible page: age, body, skin, hair colour, hair style and (for actions) outfit, one value per line. Values are dealt
  evenly; list a value twice to draw it twice as often. Body, hair style and outfit also have **women only** and
  **men only** lists, added to the shared one for that gender (so twintails or a curvy build no longer go to men). The
  shot list shows each shot's people, with **re-roll people** while it has no images; the coverage panel counts the
  cast traits too.
- **Captions are inverted.** For a character, the trigger absorbs the identity and the captions describe everything
  else. For a concept, the trigger absorbs only the concept tags and the people stay explicit, so the LoRA ties the
  outfit to the trigger rather than to one face:

  ```
  1boy, solo, serafukucpt, short hair, brown hair, glasses, sitting, from side, indoors, cafe
  ```

  The review page flags garment tags the concept tags do not cover ("outfit tags not in the concept"). Add them on the
  bible page, or they stay in the captions and split the outfit between trigger and caption.
- **Framing.** Action shots are full body or upper body. Upper-body shots are rendered full body first and then zoomed
  in a second edit, since next to a full-body mannequin Qwen ignores close framings.
- **Scene fix-up.** Concept shots that come out on a plain background where the plan has a scene (the white mannequin
  panels pull them there) get a second edit that puts the scene in and keeps everything else. The plain first render is
  kept as `shots/<shot>_<candidate>_plain.png`.
- **Test.** The suggested prompts include an unusual subject wearing or doing the concept, and the baseline again
  without the trigger, which must not show the outfit or action.
- **Regularization images** (training form checkbox, on by default for concepts; `chargen train --reg`). Before
  training, the base model renders each dataset caption without the trigger, and kohya trains on those images as
  regularization. Without them the real run's LoRA put the outfit on people whose prompt had no trigger; with them it
  did not. It roughly doubles the training steps. The images are cached in `reg/` and only re-rendered when a caption
  changes.

#### Interactions (actions with 2–3 people)

Set **People** to 2 or 3 on the bible page (the analysis reads it from the references). Then:

- **Cast.** One row per person, in the order they stand **from left to right in the first reference**; shots place
  people in that order, so a row out of order puts the wrong person in the middle.
  - **Role** says what that person does ("carries the other on their back"); leave roles empty when everyone does the
    same.
  - **Gender** makes a person from the lists a woman or a man (their hair, body and outfit then come from that
    gender's lists); "any" leaves it to **Who**.
  - **Played by** is a person from the lists, or one of your character projects (it needs a trigger word and its
    front, three-quarter, side and back panels approved) in a given **share** of the shots not rendered yet.
  - Saving a change deals the people of those shots again.
- **One mannequin panel per reference.** Each reference gets its own panel, drawn from that reference alone, with a
  **view** dropdown (front, three-quarter, side, back, from above, from below). Shots are planned only for those views,
  each copying a panel of its view, so upload the interaction from every side you want in the dataset: the camera is
  never turned around a group. Changing a view replans the shot list until shots have images.
- **Portraits.** Before the shots, each person from the lists gets a full-body portrait rendered with the Test page's
  base model, which is passed to the edit as that person's image; a cast character passes the approved panel of their
  own sheet for the shot's angle. This keeps each person's hair, skin and clothes on that person (described only in
  words, traits swap between people and the style drifts). The review page shows them under each shot: **new person
  N** redraws that person and regenerates the shot.
- **Captions** start with the counts, then the trigger, then each cast character's trigger, and describe everyone else
  as usual: `3girls, corsetcpt, rikachr, ...`. A cast character's identity tags (hair, eyes) are left out, as their
  trigger absorbs them. The review page flags a cast character drawn off-model and a shot with the wrong number of
  people.
- **Test.** With a cast character, two more rows: the character doing the interaction, and the character alone without
  the interaction's trigger (which must not show it).

> **Known limits** (from the concept and interaction test runs): men still
> come out as women now and then in skin-tight outfits, so reject those (the per-gender lists removed most of the
> feminine traits that caused it); interaction shots sometimes add a fourth figure (a second copy of someone, or a grey
> mannequin copied from the panel), which no check catches; alternate art styles are often ignored on concept shots.

#### POV actions (first person)

For an action seen through someone's eyes (a woman taking the money the viewer holds out, someone reaching towards the
camera), set **Camera** to **POV** on the bible page. The analysis suggests it for first-person references, but often
misses a camera aimed at people with none of the viewer's hands in it (such as a low view of someone holding something
out): set it by hand. The camera is fixed once the concept sheet has images.

- **People** counts who is on screen (1 or 2). The viewer is always there as well: the **Cast** card's last row,
  **The viewer**, has a role ("holds out banknotes to her") and a gender. The viewer is drawn only as hands and
  sleeves, so it is never a character; each shot deals the viewer's skin and clothes from the lists.
- **One mannequin panel per reference**, drawn from that reference alone with exactly its camera, crop and shape; the
  people (and the viewer's hands) become grey mannequins on white. The **view** dropdown describes where the viewer
  looks (eye level, looking down at them, looking up at them, they face away, ...), and **the viewer's hands show**
  says whether the reference shows the viewer's hands, arms or legs (ticked by the analysis from the tagger's
  `pov hands`). Upload every camera you want in the dataset: shots never move or reframe it.
- **Shots** copy their panel's camera and the way the people face, and vary the people, the viewer, the expression,
  the background and the style. There is no framing column. People from the lists are described in words, without
  portraits (portraits turned POV people to the front and copied the grey mannequin into the shot); a cast character
  still passes its own sheet panel. The cost: about half the shots drift from anime towards semi-real, so reject those
  you do not want.
- **Captions** keep `pov` (and `pov hands`) outside the trigger, right after it, and count the viewer's hands as a
  person when they show: `1girl, 1boy, paycpt, pov, pov hands, ...`. Prompt the LoRA the same way. The review page
  flags a missing (or unplanned) viewer's hand, a hands shot the tagger does not read as POV, and the wrong people on
  screen.
- **Test** rows all say `pov`; the baseline without the trigger must not show the action.

> From a test run: the usual mannequin panel turned every POV reference into an outside full-body view;
> the POV panel kept the camera 6/6, and its shots read `pov` 12/12.

#### Mannequin options

Two checkboxes in the **Concept** card of the bible page.

**Mannequin sheet** (on by default). Turn it off for a concept that makes the mannequins merge or disfigure. There is
then no mannequin sheet and the shots copy your references directly. Each reference becomes its own panel, for every
concept type, with a **view** dropdown; the sheet page only asks for those labels (nothing is drawn, no male mannequins,
no turned angles). Shots are planned only for the views the references show, so upload a back view to get back shots.

- **The cost: the reference people reach the dataset.** Shots name the clothes the tagger saw on the references and say
  nobody wears them unless described, but that does not stop the leak: in the GPU check a lifter still wore the
  reference man's white T-shirt in 9/16 shots, and in 7/16 the lifter was the reference man himself, whatever the plan
  said.
- The review page flags **looks like the reference people**: a hair colour or style, skin, body or (for actions) a
  reference garment not planned for that shot's people; not shoes, socks, belts or a top under a planned jacket. Check
  the flagged shots and reject those that show the reference people. The flag also fires on clean shots (a garment the
  tagger misread on a reference), and it does not check each person's planned gender, so look at every lifter-like
  slot yourself.
- In an `nsfw` or `explicit` project, a minor-coded tagger reading of the references blocks generation, since the shots
  copy them (with mannequins it is only a warning).
- The box is fixed once the concept sheet has a drawn or uploaded panel (a failed render does not count) or a shot has
  images: make a new project to change it. Ticking it again before then returns to the sheet step and drops the planned
  shots. Once shots have images, the camera and the number of people are fixed too (captions take `pov` from the
  camera).

**Depth-guided panels** (off by default). Only for group and POV actions with the mannequin sheet on, since these draw
one panel per reference.

- Each panel is drawn under the Qwen-Image-2.1 Fun ControlNet-Union with its reference's depth map (Depth Anything 3,
  made once and cached as `input/depth_<n>.png`), so it keeps the reference's pose and camera exactly, where a plain
  redraw drifts towards a pose the model knows better. The panel prompt asks for smooth, featureless mannequins, as the
  depth map carries the reference's sleeves and hems.
- This cleans up the sheet, not the shots: in the GPU check, shots copying exact overhead-lift panels were still
  shoulder sits in 7/8. Shots never get the ControlNet; on shots it turned the people into mannequins.
- **Strength** (0.6, for the first 60 % of the steps) applies to panels drawn from then on, so regenerate a panel to use
  a new value. The box itself is fixed once the sheet has images.
- Needs the two downloads in [Requirements](#per-feature). chargen only checks them at startup when a project uses depth
  panels: ticking the box in a running chargen with a missing model shows up as failed panels; untick it, or restart
  after the download.
- Whether it also stops mannequins from merging is not checked yet. If they still break, make a new project with the
  mannequin sheet off.

> From test runs: without mannequins the lift read in ~16/16 shots
> against ~11/16 with them, but the reference people leaked into most shots; the depth-guided panels kept the pose
> exactly, and their shots did not lift better.

---

### Translating an old LoRA

A LoRA only works on the model family it was trained for. chargen can carry one over: the old LoRA draws a dataset on
its own checkpoints, you review the images, and a new LoRA is trained from them for Anima or MOSS-Image.

**Supported:** characters, outfits and actions (a pose, a POV or an interaction). **Not supported:** styles, sliders,
detail LoRAs, and SD1.5 LoRAs (yet). You need at least one Illustrious or SDXL checkpoint in ComfyUI.

1. **Pick the LoRA.** On the new-project card choose **translate an old LoRA**. The list shows ComfyUI's SDXL LoRAs
   with the trigger and the most frequent training tags their files name. *unknown base* means the file does not say
   what it was made for; the probe shows whether it works.
2. **Bible.** Tags are suggested from the file. Check both triggers: the **old LoRA's trigger** prompts the old LoRA,
   and the **trigger word** is the new name that goes into the captions. *Always in its prompt* holds tags the old LoRA
   needs but the new trigger should not replace, such as `pov`.
3. **Probe** (instead of the sheet). The same prompt and seed on each checkpoint, without the LoRA and at 0.6, 0.8 and
   1.0. Pick the strength and the checkpoints that draw it well. The page also offers **tags the LoRA adds** (read with
   the LoRA but not without it); tick the ones that name your concept. They matter most when the file does not name it.
4. **Top up, review, train** on the Dataset page as usual. Shots rotate over the picked checkpoints, so the new LoRA
   does not learn one model's look.

- **Review page:** the tagger's hints say what went wrong (*concept missing*, *3 people instead of 2*, *near-copy of
  s003*). Nothing is rejected for you, and the tagger does not judge anatomy, so check hands and faces yourself. The
  Dataset page counts how often you agreed with it ("You rejected 3 of the 34 images the tagger passed").
- **Test page:** the grid gets an **original** column, the old LoRA with the same prompt in its own words, to compare
  the epochs against.
- In `nsfw` and `explicit` projects, a LoRA whose file lists a training tag describing a minor is refused, however rare
  the tag. See [Content rating](#content-rating).

---

### Scenes

Two or three trained characters in one image, each with an optional outfit or action LoRA, from the **Scenes** link in
the header. Only MOSS-Image LoRAs are supported, and only the epoch chosen with **use this epoch** on each project's
Test page.

1. **Once, and after every ComfyUI update:** `uv run chargen discover-layout` runs the regional node's discovery (it
   renders nothing) and stores ComfyUI's layout values in `projects/_settings.json`. Scenes refuse to render without
   them. `uv run chargen validate` and the server's start-up checks report a missing node or model.
2. **New scene:** a name and a layout preset: *side by side*, *facing across a table*, *one behind the other (hug)*,
   *handing something over*, *three in a row*, *two in front, one behind*.
3. **Editor:** drag a box to move a person, its corner to resize it. For each person pick the character (projects with
   a ready LoRA), optionally an outfit or action LoRA for the same box, a strength (empty: the chosen epoch's) and a
   caption. Captions should start with the person's triggers; missing triggers are put in front. Objects (the table) are
   boxes with a caption and no LoRA. Then set the whole-picture prompt, base model (empty: the one the first person's
   LoRA was trained on), rating, seed and number of images, and **Render**.
4. **Images** render one by one on the queue (`scene:<name>` jobs). Changing the settings or choosing another epoch
   fades the old images; **Render** replaces them. Failed images have **retry**.

#### Box rules

The regional node *adds* the LoRAs of overlapping boxes where they overlap; there is no "front box wins". So:

- **A box must never contain another**, nor lie mostly (over 60 %) inside it: that person would get both LoRAs, and in
  the spike both people became the same character (0/4). The editor turns such boxes red and refuses to save.
- **Overlap only where the bodies touch** (arms in a hug, hands over the table). Over a third of the smaller box is
  shown in amber as a warning.
- **The person in front is drawn last** (box 1 is behind).

In the spike, one LoRA per box got both characters right 4/4 in the coffee-table scene, the cup handover and the offset
hug, while both LoRAs on the whole image swapped or blended their outfits in most images.

The adults-only rules apply to scenes too: if the scene or any person's project is `nsfw` / `explicit`, every project
in it is checked as adults-only, a LoRA whose dataset the tagger read as a minor is refused, and so are minor-coded
words in the prompt and captions.

Scenes are stored apart from projects: `projects/_scenes/<name>.json`, images in `projects/_scenes/<name>/`. Deleting a
project lists the scenes that use it and cancels their queued images.

---

### Character designer

Design a character in a chat, with every Illustrious and Anima LoRA you have, and turn the result into a project. It
needs an SDXL checkpoint for Illustrious or the Anima base model in ComfyUI, and Basalt for the chat. The **Character
designer** link in the header lists your designs.

#### The LoRA library

The *library* (`/designer/loras`) reads the `.metadata.json` files that the ComfyUI extension
[LoRA Manager](https://github.com/willmiao/ComfyUI-Lora-Manager) keeps next to your LoRAs (title, trigger, description,
preview, adult or not) and the training tags in the files. It only reads them; without LoRA Manager there are just file
names and tags.

- **Sort:** the AI gives each LoRA a type (character, outfit, style, body, pose, action, background) and one sentence.
  New ones are sorted when you press it. **Correct** fixes what is wrong, and your corrections always win.
- **Test images** draw the same picture with and without a LoRA and list what the tagger sees only with it. Run them
  for one LoRA, the selected ones, or all the filter shows that have none yet (the button says how many images that
  is). They run when nothing else waits; **Stop the tests** ends them. No difference can mean a wrong trigger, too low a
  strength, or that the tagger has no word for the effect. Sliders are tested at the top of the strengths their
  description names. A test is redone after the trigger, strength, type or training changes. What a test showed and
  what the LoRA was trained on help the chat find and choose LoRAs.

#### A design

A design has three columns:

1. **Chat.** Say what you have in mind. The AI searches your library, changes the design at once and lists what it did,
   each with **undo**. It only suggests (with **apply**) when it would change something you set yourself, or add an
   adult LoRA to a design that is not adults-only. It never draws by itself, but offers **render now**.
2. **The design:** traits as booru tags in six groups, LoRAs with strength and trigger, subject, rating, scene and
   description. A trait you typed is locked; click the lock to let the chat change it. Every change is a version you
   can go back to. From 5 LoRAs of one model on there is a warning, never a limit.
3. **Images.** **Render** draws with both models or one of them, from the same seeds; each model uses only its own
   LoRAs. **Pin** the image you like best.
   - **Change the pinned image:** one instruction ("make her hair shorter"). Qwen-Image changes that and keeps the
     rest; LoRAs have no effect there. Pin a result to go on from it. *Left* and *right* mean the sides of the picture.
   - Under each image: your traits the tagger does not see, and what it sees besides. One click takes it over.

**Create project** makes a character project: the pinned image is the illustration, and the traits are the bible's
tags. Check it, then continue with the sheet as usual. Expressions are left out (*other*), or the new LoRA would learn
them as part of the character.

**Adults only.** The [rules](#content-rating) hold for designs too. A design counts as adults-only by its rating, by an
adult LoRA in use, or by the pinned image; a LoRA nobody knows anything about counts as adult. Then ages under 18,
"younger" and school levels are refused in every text, as is a message or edit that asks for them. An edit and a
project remember what their image was asked for, read as and drawn with (including the LoRAs), and that carries on into
concepts the project is cast in. An adult LoRA whose tags or texts name a minor is never offered. The word list is
English: a message in another language is only checked through the tags it leads to.

Designs are stored in `projects/_designs/`; the library's types, corrections and test images in `projects/_loras/`.

---

### Correcting the tagger

The WD tagger misses things and gets some wrong. The **Corrections** page fixes that. Open it with **tags** on a review
row, **correct the tagger** on the captions page, or the link at the bottom of the bible page.

1. Say whether a tag is **missing**, **wrong** or has the **wrong name**, and what to look for in plain words.
2. **Ask the AI:** it looks at each approved image the change could concern and answers only yes or no (a fraction of a
   second each, once its model is loaded). A single image can also be changed without asking.
3. Untick what you do not want and **apply**. Nothing changes before that. Existing tag captions follow; a caption you
   edited keeps your edits. Sentence captions stay as they are: use **re-caption** for a new one.

A wrong tag or name can become a **project rule** (`collar → choker`, ignore `hat`). Rules apply to every image the
tagger reads, now and later. The tagger's own reading is kept, so deleting a rule brings its tags back.

**Second opinion.** When the tagger flags a new render (not seen from behind, off-model, ...), the AI looks at it too,
once no other job is waiting. The review page shows both; **add tag** accepts the AI's reading. For a translated
concept it also checks the core tags the tagger has no word for. The number of people and their gender are not asked
about.

**Knowledge** (in the header) holds short explanations shared by all projects: the tags an entry is found by, what the
thing looks like, what it is easily confused with, and up to two example images as a reminder for you. The AI reads the
text of the matching entries (three at most) before it answers or writes a caption. It does not get the images, because
in a test it then described them instead. After a correction the app offers to save one, filled in.

---

### Does the plan suit the LoRA?

The shot plan is dealt from fixed shares, whatever the LoRA teaches. But a boots LoRA does not need portraits, and
someone sleeping does not laugh. The card **Does this plan suit the LoRA?** on the Shots page (on the Dataset page for
imports and translated LoRAs) sets that per value:

1. Check the line that says what the LoRA teaches. Plain words work best ("thigh-high boots", "sleeping").
2. **Check with AI** asks one short question per framing, pose, expression and place (a fraction of a second each, once
   the model is loaded). It needs no image and runs right after the current job, ahead of waiting renders. Where the AI
   is sure a value does not suit, the card proposes **never** (a place: **rarely**); where it is not sure, the value is
   listed as "not sure" and stays on normal.
3. Set each value to **normal**, **rarely** (a quarter as often) or **never** and press **Apply and replan**. The
   switches also work without the AI.

Only shots without images are replanned, and only those that need it. Shots with images stay; the review page marks
those that do not suit. Re-rolls, added shots and top-ups follow the settings. A value you choose yourself (in a row,
or with **+1** on the review page) always wins. A coverage target that nothing can fill any more no longer blocks the
dataset. The card also says when too few shots show what matters (the whole outfit, or a character's face).

The AI is wrong now and then: in a test it missed 3 of 53 values that do not suit and flagged 4 of 54 that do. It is
not asked about alternative outfits or angles other than front and back.

---

### Content rating

Every project has one of Anima's four rating tags: `safe` (the default, and what older projects load as), `sensitive`,
`nsfw` or `explicit`. Choose it when creating the project, or change it on the bible page.

| Where | Effect |
|---|---|
| **Captions** | Export writes the rating as the first tag of every caption (`explicit, 1girl, solo, ...`; in `multi`, in front of both halves). It is not stored in the captions, so a change only needs another export. |
| **Test grid, reg images** | Prompted with it (`masterpiece, best quality, score_7, explicit, ...`); saved grid prompts follow a rating change. Interaction portraits stay `safe`: they are reference faces. |
| **Training** | Refuses an export made under another rating ("export the dataset again"); the export records it in `dataset/export.json`. Reg images follow the export's rating. |
| **Projects page** | Non-safe projects get a pill; `nsfw` and `explicit` thumbnails are blurred until you tick "Show NSFW" (remembered per browser). Inside a project nothing is blurred. |

#### Adults only

`nsfw` and `explicit` projects are adults only. The app flags; it never removes anything for you.

- **Blocking:** minor-coded tags or words (`child`, `loli`, `shota`, `aged down`, `teen`, ...) and minor ages. They are
  looked for wherever a prompt is built from: bible tags and texts (description, outfit, setting, style), a cast
  character's own project, the people pool, the alternate outfits and styles in use, each planned shot's values and
  prompt override, each panel's notes and override. They are kept as typed but listed, with their location, in a red
  banner on every project page, and they stop every generation (sheet, shots, test grid, training) and the export until
  you fix them or lower the rating. Test-grid prompts you write yourself are checked when the grid renders.
- **Warnings only** (yellow, on the bible, sheet and shots pages): borderline tags (`school uniform`, `serafuku`,
  `gym uniform`, ...), a pool age that is not a known adult one, and what the tagger read on the references (you cannot
  edit those, so they do not block while the mannequin sheet stands between them and the shots; see
  [Mannequin options](#mannequin-options)).
- **Images** the tagger reads as a minor (in its pass on the render, or the caption pass, which also covers uploads and
  sheet panels) are flagged on the review page and cannot be exported; borderline readings are flagged too. A
  correction or rule never hides this, since the check also uses the tagger's own reading. The AI is never asked a
  question with a minor-coded word in it, and a knowledge entry with one cannot be used by these projects.

---

## Training

Training runs [kohya sd-scripts](https://github.com/kohya-ss/sd-scripts) in its own uv environment (`training/`, with
Python 3.12 and PyTorch 2.8 for CUDA 12.8, as RTX 50-series GPUs need), separate from the app. No global `accelerate`
or Python setup is needed.

```bash
uv run chargen setup-training             # once: clones sd-scripts (pinned commit), installs ~3-4 GB
uv run chargen train Rika                 # or double-click projects/Rika/dataset/train_example.bat
uv run chargen train Rika --epochs 8 --dim 16 --lr 1e-4
uv run chargen train Rika --model anima-base-v1.0.safetensors   # another base model (and backend)
uv run chargen train Rika --dry-run       # only print the command
```

`train` uses the project's base model (the Test page's choice, or `--model`) and that backend's defaults for whatever
`--epochs`, `--dim` and `--lr` leave out. It looks up the model files in ComfyUI's model folders, asks ComfyUI to unload
its models (training needs the VRAM; ComfyUI reloads them on its next job), and after an Anima training converts every
saved epoch for ComfyUI.

> [!CAUTION]
> A new training replaces the previous run's LoRA files. Copy them elsewhere first if you want to keep them.

### Backends: MOSS-Image and Anima

The backend comes from the base model's name: a file name containing `anima` is Anima, one containing `moss` (such as
`hassakuMoss2`) is MOSS-Image; otherwise its ComfyUI subfolder decides (`Anima\custom.safetensors`). New projects start
on MOSS-Image with `hassakuMoss2.safetensors`; projects made earlier keep their Anima base model.

| | MOSS-Image | Anima |
|---|---|---|
| **Model files** | the diffusion model, Qwen3.5-9B, flux2-vae; sd-scripts' `moss_image_train_network.py` | Anima base, Qwen3-0.6B, Qwen-Image VAE |
| **Test template** | `workflows/moss_test.json` (30 steps, CFG 5, euler / sgm_uniform, skip-layer guidance on layer 22 for the first half) | `workflows/test.json` |
| **Training defaults** | rank 16, LR 1e-4, 4 epochs, every epoch saved | rank 32, LR 2e-5 (the model card's starting point), 10 epochs, every 2 saved |
| **Speed** (RTX 5090) | ~1.7 s/step: 44 images × 10 repeats × 4 epochs ≈ 50 min | ~1.8 s/step: the same dataset ≈ 2¼ h |
| **LoRA files** | loaded by ComfyUI as they are | converted to `*_comfy.safetensors` after training |
| **Scenes** | yes | no |

- Anima always trains on the Anima base, as its model card says; a picked Anima finetune such as hassakuAnima is only
  the model the grid renders with.
- Each training records its backend, base model and trigger in `lora/run.json`, and the Test grid only offers base
  models of that backend. Queueing a training on another backend switches the grid's base model right away; if that
  training is cancelled or fails, the grid refuses to render the older run until you pick a base model of its backend
  again.
- MOSS-Image barely reads the rating tags, so on MOSS the prompt's subject decides what is shown, not `safe` /
  `sensitive` (`safe` still drew bikinis at the beach). The quality prefix is kept on both backends; it does no harm on
  MOSS.
- The sheet, shots and captions are always made with Qwen-Image-2.1 and the WD tagger, whichever backend trains.

### Fitting MOSS-Image into the free VRAM

MOSS-Image training at full speed fills a 32 GB card almost completely. So once ComfyUI has unloaded its models,
chargen measures the free VRAM (with `nvidia-smi`) and fits the training into it. The first line of the training log
says what it chose:

| Free VRAM | Strategy |
|---|---|
| ≈ 29 GB or more | Full speed: 16 of the model's blocks keep their activations instead of recomputing them (`--gradient_checkpointing_skip_blocks`, ~1 GB each) |
| less | Fewer blocks are kept, a few per cent slower (down to none at ~13 GB) |
| below that | Blocks are swapped to system RAM (`--blocks_to_swap`), clearly slower |
| below 9.5 GB | Training is refused; the previous LoRA stays as it was |

ComfyUI sometimes keeps several GB after unloading; restarting it before a training gives the card back. If a step
takes far longer than 2 s (the log on the Test page shows `s/it`), something took the VRAM after the measurement and the
training spills into system memory: **cancel** it, close what uses the GPU and train again. `train --dry-run` prints the
command for a full card.

### Testing in ComfyUI

The test grid uses the LoRAs through ComfyUI's own loras folder: rendering links each epoch (a hardlink on the same
drive, otherwise a copy) to `loras/chargen/<project>/<run id>/`, so in ComfyUI they appear as
`chargen\<project>\<run id>\<trigger>-000004_comfy.safetensors`. The folder of an older run is removed when the next
one is tested. Rendering needs the backend's workflow models; `uv run chargen validate` checks them (a ComfyUI without
any MOSS-Image model gets one warning, not a problem).

---

## Publishing to Civitai

**Civitai**, in the column of the epoch in use on the Test page, opens a page with everything civitai.com's upload form
asks for. Copy the fields and drop the files into the form, or let chargen upload them as a draft. Sensitive, nsfw and
explicit LoRAs belong on civitai.red: the page then links there, and the draft is made there.

- **Fields** are suggested from the project and editable: name, tags, description, version name, base model, trigger
  words, recommended / lowest / highest strength, epochs, training steps, and "Version changes or notes" for your
  changelog. Epochs, steps and the training list in the notes are read from the LoRA file itself; lowest and highest
  strength are yours to fill in (the Test grid shows one strength) and may stay empty. Each field has a copy button;
  tags and trigger words are copied one by one, as the form takes them. **Copy with formatting** keeps the
  description's paragraphs and lists.
- **Showcase images** are the finished Test-grid images of the epoch in use. The row without the trigger is off by
  default, and the old LoRA's column of a translated project is never offered.
- **Prepare files** writes `projects/<name>/civitai/`: the LoRA for ComfyUI as `<trigger>.safetensors`, and the images
  as `01.png`, `02.png`, ... with prompt, seed, sampler and the LoRA's hash in the format Civitai reads, but without the
  ComfyUI workflow. The page says when they are out of date. The LoRA file is the trained one unchanged: it also holds
  the training settings and the training tags with their counts, which anyone who downloads it can read.

`nsfw` and `explicit` projects go through the adults-only guard first, the page's own texts included (see
[Content rating](#content-rating)). For imported images and translated LoRAs the page reminds you to check that you may
share the result.

### Upload as draft

Optional. Create an API key in your Civitai account settings (full access, or write access to models and media) and put
it into a `.env` file next to the projects folder. git ignores that file, and the key is never shown or logged:

```
CIVITAI_API_KEY=...
```

Once the files are prepared, **Upload as draft** creates the model, the version, the LoRA file and the images on your
account, all as drafts only you can see.

> [!IMPORTANT]
> **chargen never publishes.** Open the draft, look it over and publish it on Civitai yourself. chargen does not fill
> in the permissions (Civitai's defaults allow commercial use) or whether the model shows a real person: check both
> before you publish.

- A failed or cancelled upload is **continued** where it stopped; what was sent is not sent again. Later changes to the
  fields do not reach what is already on Civitai: edit them there.
- When Civitai's answer to a step was lost, the page says what may already be there. Check your drafts and delete it
  before you go on, or you get it twice.
- The project is checked again before every step: one that is no longer allowed, or now belongs on civitai.red, stops.
  Files cannot be prepared and no training can be started during an upload.
- **Add as new version** puts another epoch or training on the same model; **Upload as new model** starts over. chargen
  never deletes anything on Civitai.
- The site counts as civitai.red when the project is rated sensitive or higher, its LoRA was trained or tested as that,
  or "mature content" is ticked. A draft begun on civitai.com is not continued once that is the case.
- These are the calls Civitai's own website makes, not a documented API, so they can break when the site changes.
  Copying the fields by hand always works.

---

## Reference

### CLI

Global options: `--comfy` (default `http://127.0.0.1:8188`), `--projects` (default `projects`), `--workflows` (default
`workflows`).

| Command | Purpose |
|---|---|
| `chargen serve [--host H] [--port 7860]` | Run the web UI |
| `chargen validate` | Check the workflow templates, models, custom nodes and Basalt against the running ComfyUI |
| `chargen spike --input IMG --name N [--shots 5] [--trigger T]` | Run the full pipeline headless, auto-approving the first candidate |
| `chargen setup-training` | One-time: clone kohya sd-scripts and create the training environment |
| `chargen train NAME [--model M] [--epochs E] [--dim D] [--lr LR] [--reg/--no-reg] [--dry-run]` | Train the LoRA for an exported dataset |
| `chargen discover-layout [--model M]` | Measure the regional LoRA node's layout values (once, and after every ComfyUI update) |

### The AI: Qwen4 in Basalt

chargen starts the Basalt server when it first needs it and stops it when chargen ends, also after a crash. If a Basalt
server already answers on the port, chargen uses that one and never stops it, but it does unload its model.

- **Configuration:** `projects/_settings.json`, key `basalt`. These are the defaults (`dir` is a folder named `basalt`
  in your home folder); `model` is relative to `dir`, or absolute.

  ```json
  {"basalt": {"dir": "C:/Users/<you>/basalt", "model": "models/Qwen4-35B-A3B-NVFP4.basalt", "port": 8080}}
  ```

- **GPU sharing:** the model takes about 22 GB, so it never shares the card with the image models or a training. Before
  the first question chargen makes ComfyUI free its models; before the next render or training it unloads the AI's. A
  switch costs 12 to 28 seconds, which is why second opinions wait until no other job does. The tagger runs on the CPU
  and changes nothing.
- **Your own ComfyUI work:** the AI waits until ComfyUI's queue is empty before it takes the card, and gives it back by
  itself two minutes after its last question.
- **Logs:** `projects/_basalt/server.log`.
- **Prompts:** what the model is told before each kind of question is in `src/chargen/llm_prompts.py`.

### Project layout

```
projects/<name>/
  project.json                 all state (atomic writes; safe to stop and restart)
  input/ sheet/ shots/         source image(s), sheet panels, generated candidates
  import/                      imported images (import projects only)
  probe/                       the probe's images (translated LoRAs only)
  dataset/
    images/<id>.png + .txt     ~1 MP images; one caption file per image
    dataset.toml               kohya sd-scripts dataset config
    train_example.bat          double-click launcher: uv run chargen train "<name>"
    character_bible.json         (concept projects: concept_bible.json)
    character_sheet.png          (concept projects: concept_sheet.png, the mannequins; not a training image)
  lora/                        after training: <trigger>.safetensors (+ earlier epochs; Anima: each with a
                               *_comfy.safetensors copy for ComfyUI); run.json, train.log
  test/                        the test grid's images
  civitai/                     prepared Civitai upload files
projects/_knowledge/           knowledge entries and their example images
projects/_scenes/              scenes (<name>.json + images)
projects/_designs/             character designs
projects/_loras/               LoRA library types, corrections and test images
projects/_settings.json        layout values, Basalt configuration
```

Captions use the format chosen on the bible page. The default, `multi`, writes the natural-language caption and the
tag line as two candidates separated by `---===---`; kohya picks one at random on each step.

### Workflows

`workflows/sheet.json`, `shot.json`, `describe.json`, `test.json`, `moss_test.json` and `sdxl_lora.json` are ComfyUI
API-format graphs. The app finds nodes by their **title**:

| Title | Node | In |
|---|---|---|
| `IN_PROMPT` | `TextEncodeQwenImage21` | sheet, shot |
| `IN_REF_1` … `IN_REF_10` | `LoadImage`, each wired **directly** to `IN_PROMPT`'s `images.image_k` | sheet, shot |
| `IN_LATENT` | `EmptyLatentImage` (canvas size) | sheet, shot |
| `IN_SEED` | `KSampler` (`seed`) or `RandomNoise` (`noise_seed`) | sheet, shot |
| `OUT_IMAGE` | `SaveImage` | sheet, shot |
| `IN_IMAGE`, `OUT_TAGS` | `LoadImage`, WD14 tagger → `PreviewAny` | describe |
| `IN_MODEL`, `IN_LORA` | `UNETLoader` (Anima), `LoraLoaderModelOnly` | test |
| `IN_PROMPT`, `IN_NEGATIVE` | `CLIPTextEncode` | test |
| `IN_LATENT`, `IN_SEED`, `OUT_IMAGE` | `EmptyLatentImage`, `KSampler`, `SaveImage` | test |
| the same titles | `UNETLoader` (MOSS-Image), `LoraLoaderModelOnly`, `CLIPTextEncode`, `EmptyFlux2LatentImage`, `KSampler`, `SaveImage` | moss_test |
| `IN_CHECKPOINT`, `IN_LORA` | `CheckpointLoaderSimple`, `LoraLoader` (an old LoRA being translated); the other titles as in test | sdxl_lora |

- `sheet.json` uses the full model at 25 steps; `shot.json` uses Turbo at 8 steps.
- `uv run python tools/build_workflows.py workflows` regenerates the Qwen-Image workflows from ComfyUI's official
  Qwen-Image-2.1 templates. `test.json` is written by hand after ComfyUI's Anima template (30 steps, CFG 4, euler /
  simple).
- Scenes render `moss_test.json` without its LoRA node, with `MossRegionalLora` between the model and the sampler; the
  node writes the layout prompt into `IN_PROMPT`.
- You can edit the workflows in ComfyUI as long as you keep the titles and export with *Export (API)*.

---

## Development

```bash
uv run pytest -q                                 # unit, pipeline (FakeComfy) and web tests
uv run python tools/tag_check.py --csv <ComfyUI>/custom_nodes/ComfyUI-WD14-Tagger/models/wd-eva02-large-tagger-v3.csv
                                                 # after editing default poses, pools or alt outfits
```

Captions keep only tags the WD14 tagger knows, so a new pose, hair style or outfit must be a tagger tag;
`tools/tag_check.py` checks them against the tagger's CSV (or set `CHARGEN_TAGGER_CSV` instead of `--csv`).

**Known limitation:** when a full-body shot has the same angle as its sheet panel, the model tends to copy that panel's
pose.
