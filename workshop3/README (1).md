# Stage Design (Stage Atlas)

A local interface for the scraped stage-design dataset (images from V&A and Wikimedia Commons, sounds from Freesound).
It searches the data with words, filters it with machine-learning measurements, and translates a picture and a sound
into a Blender stage through MCP.

## Run order
1. Put this folder anywhere. Open `01_Stage_Atlas_Build.ipynb` and set `PROJECT_DIR` (the folder with `dataset.csv` and `raw/`).
   Run all cells. Use `PROFILE = "fast"` first, then `"best"` for the final checkpoints.
2. Open `02_Stage_Atlas_Launch.ipynb`, set `PROJECT_DIR` again, run the cells down to "Start the interface".
3. In the page: search, filter, press + on pictures, "Use as score" on a sound, "Build stage", then "Send to Blender".

Or from a terminal: `python app.py --project "C:\path\to\HW2"` and open http://127.0.0.1:8770

## What is measured
| Layer | Tool |
|---|---|
| light colour, key, warm/cool, direction, bright sources, gel colour | numpy image analysis (`stage_features.py`) |
| set detail, structure, symmetry | numpy image analysis |
| word search over images / "looks alike" | CLIP ViT-L/14 / DINOv2-large |
| objects | YOLO26 |
| set pieces and depth for the virtual set | SAM 2.1 and Depth-Anything-V2 (`set_extract.py`) |
| word search over sounds | CLAP |
| loudness curve, tone, rhythm | numpy / librosa (`atlas_build.py`) |

## The translation (image + sound -> stage)
- Each bright source in a picture becomes a spotlight: its position decides which instrument and where it points, its colour becomes the gel, its size the beam.
- Several pictures become cues on a timeline with fades between them.
- The sound's loudness curve drives intensity; onsets add short flashes; brightness of the sound tints the light cool or warm.
- Set pieces cut from the first picture become flats; depth decides how far upstage they stand.
- `scene_spec.py` makes the plan; `blender_stage_builder.py` writes one Blender Python script from it; `mcp_bridge.py` finds the code-running tool on the MCP server and sends the script.

## Blender and MCP notes
- Needs Blender 5.1+ with the Blender Lab MCP add-on running. The tool name that runs Python is discovered at run time ("Test connection").
- The script only rebuilds the collection called `StageAtlas`. Use a copy of your .blend file anyway: MCP runs the code it receives without a safety check.
- "Download script" saves the same script so you can paste it into Blender's Scripting tab if the MCP link is not available.

## Files
`app.py` backend, `static/index.html` interface, `atlas_build.py` catalogue builder, `stage_features.py`, `set_extract.py`, `scene_spec.py`, `blender_stage_builder.py`, `mcp_bridge.py`.


## Version 2: categories, set design from drawings, costumes
- Pictures are sorted into **Photos**, **Hand-drawn designs** and **Costumes** (`design_tools.py`): CLIP zero-shot on the saved embeddings, words in title/tags, and paper/flat-colour statistics. You can change any picture's category in the interface (open it, change Category); the choice is saved in `atlas/overrides.json`.
- **Set design:** pick one hand-drawn design ("as set"). It is cut into pieces (SAM, or a plain region split); each piece gets a role from its shape and place: backdrop, wing, platform, hanging piece, scenery, sculpture. In Blender each piece is a cut-out of the drawing on a plane, thickened with a Solidify modifier (platforms and sculptures get depth). Depth comes from Depth Anything (or the position in the picture).
- **Costumes:** pick any number of costume pictures. The figure is cut out of its background and stands on stage at the side (left/centre/right) and depth (front/mid/back) you choose. These are flat cut-out figures, not 3D models.
- **How the set and costumes change the light** (`scene_spec.apply_context`):
  1. The set's main colour tints every lit instrument by 18 %.
  2. A bright set lowers the light level (down to 75 %), a dark set raises it (up to 120 %).
  3. The two back instruments wash the backdrop in the set's second colour; the darker the set, the stronger.
  4. The world ambient light takes the set colour.
  5. For each costume (up to three), the nearest front-of-house instrument aims at the figure with a neutral warm light tinted 25 % by the costume colour; darker costumes get more power.
  6. Sound works as before: loudness, onsets, brightness.
- Lighting cues still come from any picture; you can use several.
- Honest limits: a drawing is not a 3D model. The result is a layered cut-out diorama with depth, which reads well from the audience camera and is less convincing from the side.


## Version 3: real 3D from the drawings, costumes worn by mannequins, moving characters, moving camera
- **Stairs, columns, sculptures are geometry** (`shape_analysis.py`, `geometry.py`). The drawing is cut into pieces; bands of the same width stacked on top of each other (how a segmenter often returns stairs) are merged. Regular horizontal edges are counted as steps, and the stairs become that many stacked boxes. A tall thin piece with a constant width becomes a column (a lathe with plinth and capital). A sculpture is revolved around its vertical axis from the width of its outline, ring by ring, with the colour of each band. Platforms are boxes. Wings, backdrop, hanging pieces and scenery stay textured cut-outs.
- **Check and correct the reading.** After "as set" the interface shows the drawing with every piece tinted by its role, and a list where you can change the role (including `off`) or the number of steps. Heuristics on drawings can be wrong; this is the manual override.
- **Costume analysis** (`shape_analysis.costume_model`): silhouette mask, head / shoulder / waist lines from the width curve, trousers or skirt (two separate leg runs at the bottom = trousers), colours of skin, hair, torso, sleeves, skirt, hem and shoes, and a garment profile (rings from the silhouette width). The picture "what was read" is shown under each costume.
- **Mannequin** (`mannequin.py`): hips, torso, head, two arms, two legs, all from geometry, with joints. The garment is a revolved shape from the drawn silhouette, in the colours read from the drawing. This is a stylised garment, not cloth simulation and not a 3D reconstruction of a person.
- **Choreography** (`choreo.py`, baked in Python so the preview and Blender show the same): each character walks to a pool of light (the brightest first, then the others) and circles in it; walking speed follows the loudness of the sound; on every onset they hop and raise their arms; they keep apart and stay on stage. The front light of each costume follows its character.
- **Camera**: wide shot; follow one costume; first person (eyes of one character, looking where they walk or at the brightest light); or cycle (a different shot at every cue: wide, follow 1, eyes 1, follow 2, ...). The camera is baked as keyframes (position, aim point, lens) with smoothing.
- **Preview without Blender**: the plan shows moving characters with their facing and the camera; the front view shows the dressed mannequins; the "3D snapshot" button draws the same geometry and pose with matplotlib.
- **Haze** now adds a volume scatter to the Blender world (density = haze x 0.02). Untested in a real Blender here; if it does not appear you get a warning line in the result.
- Honest limits: tested here with mock Blender (every script runs against a stand-in for `bpy`), a fake MCP server and synthetic drawings. Not tested here: real Blender, SAM and real museum drawings. Complex drawings will be misread sometimes; use the piece list to fix them.

## Version 4: a third dataset (videos), fragments, movement from video, a local agent

- **Videos dataset (3rd modality).** `video_catalog.py` searches Internet Archive and Wikimedia Commons for stage videos (notebook cell 6b), samples each video at 5 Hz, and extracts lighting from key frames, tracked performers (YOLO26 pose when `ultralytics` is installed, otherwise a simple fallback), arms-up and energy. Videos are searchable by word (CLIP on key frames) and filterable in the Videos tab.
- **Fragments.** The costume silhouette is split into parts (hips/garment, head, legs, arms) and the drawing is wrapped onto them with front-projection UVs (option "wrap texture"). Arms keep plain colours.
- **Movement from video.** A video's performer track becomes a choreography (feet = bottom centre of the box -> stage floor). "Save as motion" stores a generated choreography as a new searchable item (`atlas/generated.json`).
- **Director agent (Ollama).** `agent.py` talks to a local model (`ollama pull qwen2.5:3b`, unloaded after 1 minute). Search proposes candidates, the model chooses a JSON plan, the plan is validated against the candidate ids, and a plain search fallback is used if Ollama is off.
- Install: `pip install opencv-python` (and optionally `ultralytics`). Check Ollama with notebook cell 6c.
- Limits: arms are not textured; SAM 3 / SAM 3D / DINOv3 are not integrated; the camera follow/POV modes come from Version 3.

- **Solid figures and solid set (V4b).** `relief.py` turns a cut-out into a rounded 3D slab that follows the drawn outline (thickness from the distance to the silhouette). The costume figure is split into head, torso with garment, arms (and legs for trousers) and every fragment is a slab, so the figure keeps the drawn silhouette (hat, spread arm, wide skirt) and the limbs still move. Set pieces (wings, scenery, hanging pieces) become slabs too, and the backdrop is bent by the depth map (Depth-Anything; without it the backdrop stays flat). Switch it off with "Make the set pieces solid 3D".

- **Stage dressing and look (V4c).** Every scene gets a West End style theatre by default: gilded proscenium arch, red velvet house tabs and swag valance (the curtain opens during the first seconds), black legs and borders, a back cloth, apron, orchestra pit with a brass rail, footlights and board lines. Option "Stage dressing" (theatre / curtain already open / bare stage). Option "Cinematic look" adds AgX colours, a reflective floor, visible lamps and truss, light beams in the haze and depth of field. Set the "Haze" higher for stronger beams.

## V4d - your own videos with full skeleton
- Put your videos in a folder, set `MY_VIDEOS_DIR` in notebook section 6d, run the cells.
- `video_catalog.analyse_video` now stores 17 YOLO-pose joints per person (`atlas/motion/<id>.json`, `tracks[].kp`), figure angles (`tracks[].joints`: armL, armR, legL, legR, lean) and a workshop-style table `atlas/motion/<id>_pose.csv`.
- `video_catalog.skeleton_overlay` draws the skeleton on the video.
- Choose the video as Motion in the interface: mannequins follow the paths and move arms and legs from the skeleton.

## V4e - articulated dancer from video
- `video_catalog.rig_angles` turns the 17 YOLO-pose joints into rotations for chest, upper arms, forearms, thighs and shins (side view is auto-detected from the shoulder width; set `vc.POSE_VIEW` to force "side" or "front"). Jumps and facing direction are read too. Stored as `tracks[].rig` in `atlas/motion/<id>.json`.
- `mannequin.dancer_figure` is a jointed figure (plain colours from the costume). It is used instead of the drawn-costume figure when the Motion video has a skeleton (option `dancer`, default on).
- `blender_stage_builder` keys x and y rotation of every joint; `scene_preview` shows the same pose.
- Videos analysed before this update must be analysed again (notebook 6d) to get `rig`.

## V4f - set fragments, dancer agents, scene change
- The set is back to flat picture fragments (checkbox "solid 3D" is off by default).
- Dancer agents: raw/videos/<choreographer>/ is one agent's archive; raw/agents/<choreographer>.txt is what the agent knows about them (notebook 6e writes it from Wikipedia). Every costume is Agent A, B, C...; the local model picks a video and a mood (energetic / calm / varied) from its own archive and answers the agents before it. An excerpt of the video with that mood is used. Without Ollama a rule chooses and says so.
- Scene change: "as 2nd scene" on a hand-drawn design; the set swaps at the chosen second (also in Blender, with hide keyframes).

## V4g – Mixamo human model (X Bot)
Put the downloaded `X_Bot.fbx` (Mixamo, T-pose, FBX Binary) into `<project>/raw/models/` (or set `STAGE_ATLAS_HUMAN_MODEL` to its path).
When "Build in Blender" runs, every dancer is replaced by the model, scaled to 1.75 m, tinted with its costume colour, and its bones are
turned to point where the video skeleton points (direction based, so Mixamo's bone rolls do not matter). The rig is the standard
`mixamorig:` skeleton. If the import fails, the primitive dancer stays and the log shows a STAGEATLAS_WARN line.

### Several models (V4h)
Put as many Mixamo `.fbx` files as you like into `<project>/raw/models/` (X Bot, Y Bot, ...). Each added dancer gets its own model.
A file whose name contains the choreographer (`pina_bausch.fbx`, `wayne_mcgregor_Y_Bot.fbx`) is used for that agent; the others are
given out in turn. The first model is also stored in `spec["world"]["human_model"]`.

## V4i – the set as fragments (no 3D shapes)
The chosen design is cut along its faces (set_extract._masks_fragments: colour clusters, thin bridges cut): every column, beam and flight of
stairs is a piece of its own. Each piece is only a picture (a cut-out PNG with transparency) on a flat plane. The planes stand at 7
depths between the front of the stage and the back; a piece on a nearer plane is made smaller by the same ratio as its distance to
the camera, so from the audience the design looks exactly like the drawing and the dancers can walk in front of, behind and between
the planes. No stairs, boxes or revolved columns are built any more (set `solid_set` to True only if you want the old 3D shapes).
The backdrop is the same picture with the fragments painted out, so nothing is seen twice. Dancers are always the plain articulated figure
or your Mixamo model; the soft costume dummies are gone. "From the audience, with the pictures" in the snapshot list shows the result without Blender.

## V4j – costume worn, choosing a person, up to 3 scenes
- With a Mixamo model every vertex is painted by body part (skin and hair on head and hands, the costume's sleeve / torso / leg / shoe colours) and the costume picture is projected from the front on torso, hips and legs (blender_stage_builder.costume_vcols). If this fails the model gets one colour.
- A dancer can copy one person of a video: pick "person" in its costume row (thumbnails when the video has several people).
- Scenes: the set plus up to two more designs ("as next scene"), each with its own start second ("Spread the changes evenly" resets them).
- Length of the piece = the shorter of the Length box and the sound (the sound is read for its first 60 s only).


### V4k - curtain show
The curtain stays shut for 1 s, opens (music starts), dancers and the video excerpt start when it is open (default 4 s), the music fades out at the end and then the curtain closes. Options: 'Curtain opens first...', 'Curtain opens by second', 'Ending (fade and close)'. Light cues keep the times you set.

### V4l - floor and gravity
Jumps are free flights under gravity (height from the video, flight time sqrt(8H/g)); everything else is on the floor. In Blender the lowest part of the body (feet, knees, hips when sitting, hands) is put on the floor every frame.

### V4m - set fills the wall
Option "Stretch the drawing to fill the whole back wall" (default on): the backdrop covers the whole wall and the fragments spread over the full stage width. Off keeps the proportions of the drawing.

### V4n - cloth
Skirts, robes and dresses (costumes whose model has no legs) get a cloth garment in Blender: a tube built from the drawing profile, pinned at the waist to the Hips bone, with the body as collision object. Option "Cloth physics". Press Play from frame 1 once so Blender simulates it.

### V4o - grounded fragments
Every fragment except hanging pieces is continued down to the floor (a "_foot" plane in the colour of the piece).

### V4p - dancers in front, cloth off by default
Dancers stay on the front strip of the stage (y 0.7 to 1.9 m) and every set piece stands behind them (nearest plane 2.5 m). Option "Dancers always stay on the front". Cloth physics is now off by default (slow).

### V4q - no extra blocks
The coloured "_foot" blocks are gone. Only tall narrow pieces (columns) are stretched down to the floor with their own picture; nothing else is added.

### V4r - follow spot
Every dancer gets its own follow spot (from the front-of-house bar) that tracks the dancer all the time. It comes up when the curtain is open and fades with the music. Option "A follow spot on every dancer".

### V4s - MotionBERT and calm windows
pose3d.py + notebook section 6f lift the YOLO 2D skeleton to 3D with MotionBERT; the bone directions of the Mixamo model then come from the 3D joints (option "Use the 3D pose"). A calm agent now picks a quiet part of the video, not the part where the dancer stands still.

### V4t - front view shows the pictures
The front view in the browser drew sculptures as ellipses and columns as boxes even when the fragment has its own picture. Pieces with a picture are now drawn with the picture.

### V4u - solid set in small parts
With "Make the set pieces solid 3D" every piece with geometry is sent to Blender as its own small script, so the first script stays small (it was 600 KB and the link dropped).

### V4v - bare stage by default
The default stage dressing is now "Bare stage": no proscenium, curtain, gold frame, borders, footlights or pit. Without a curtain the show starts at once (the intro wait and the closing curtain only exist in the theatre dressing).

### V4w - 3D mode, first-person view, drawn path
- Set pieces: tick "3D mode" to build round shapes (ellipsoids), columns/boxes, platforms and stairs as solid forms standing on the floor. Untick for flat picture fragments.
- First-person camera now looks where the dancer's body faces, from eye height, and the dancer can face forward or backward.
- Draw a path on the stage plan; the dancers walk along it and set pieces near it slide aside or are removed.

### V4x - Stage Design layout
- The interface is called Stage Design. The filters are one Filter drop-down beside Search. Photos are "Lighting" and hand-drawn designs are "Set design"; Score is Sound.
- Only two options are left to choose: 3D mode and the drawn path. Everything else is fixed (bare stage, no curtain, no cloth, follow spots, MotionBERT when available).
- The back picture runs into both side walls. The first-person eye is 26 cm in front of the head, so the dancer's own head is not seen.

### V4y - plan options, 30 s, fade-out, shared movement, leg motion
- The options (length, sound reaction, haze, camera, 3D mode, the path box) sit between Sound and Stage plan; the path is drawn in its own box. Length defaults to 30 s.
- With no curtain the music still fades out over the last 3 seconds (preview and Blender).
- If the chosen movement video has fewer people than there are dancers, every extra dancer dances a person of the video too (a few seconds later and a little to the side).
- The legs get a step when the dancer travels and a knee bounce on the beat, so that legs are never frozen when the video barely shows them.

### V4z - one path per dancer
- In the path box choose Dancer 1, 2, 3 ... and draw a path for each (different colours). A dancer without a path moves by itself. The set keeps clear of every path. (API: options.paths = list of paths, one per dancer.)

### V4aa - black back board
- A black board stands right behind the back picture (the whole width and height of the stage), so nothing but black shows around a small picture.

### V4ab - full back wall, length = music
- With "stretch" on (the default), the back picture now covers the whole back wall from floor to top and from wall to wall.
- Length stays at 30 s (it is not changed by the sound; the music fades out over the last 3 s).

### V4ac - back picture keeps its proportions
- The back picture covers the whole wall with its own proportions (like "cover"): it is scaled up until the wall is full and the part that sticks out is cut off (spec: backdrop `uvcrop`). It is no longer stretched.
