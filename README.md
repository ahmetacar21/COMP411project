# Rubik’s Cube Solver with Vision and Commutator-Based Neural Planning

This project is an end-to-end Rubik’s Cube solving system that combines computer vision and neural networks with a commutator-based solving strategy. It detects the state of a real Rubik’s Cube using a camera, constructs a virtual cube representation, and predicts the sequence of commutators required to solve the cube.

The project was developed by **Ahmet Faruk Acar** and **Jiangfan Tang** for the **Comp411 / Comp511** course at **Koç University**, Fall 2025.

---

## Components

### 1. `rubikscube/` – Neural Cube Solver

Contains the code for training a neural network that solves the Rubik’s Cube using **commutators**.

- Scrambles are generated automatically.  
- Each scramble is labeled using the **inverse commutator of the last applied commutator**.  
- This enables supervised learning of commutator-based solving strategies.  
- The trained model predicts which commutators should be applied to solve a given cube state.

---

### 2. `corner_regressor/` – Corner Detection Network

Trains a neural network that predicts the **four corners of a Rubik’s Cube face** in a camera image.

- The dataset is fully collected and labeled by us.  
- Images and labels are stored in the `photos/` folder.  
- Corner labels are stored in `corners.json`.

This model is used during the demo to localize and normalize each face of the cube.

---

### 3. `sticker_classifier/` – Sticker Color Classifier

Trains a neural network that predicts the color of individual cube stickers.

Pipeline:

1. The corner regressor predicts the 4 face corners.  
2. The face is warped into a square.  
3. The square is divided into a **3×3 grid** (9 patches).  
4. Each patch is fed into the sticker classifier.  
5. The model predicts the color of each sticker.

Sticker labels are stored in `labels.json` inside the `photos/` folder.

---
## Pretrained Models

The corner regressor model is too large to be hosted directly on GitHub.

Download it from:
- 🔗 [Corner Regressor Model (Google Drive)](https://drive.google.com/file/d/1UoBeWHQLvgtA1MUu7uwdm_T71YFvAWQ5/view?usp=drive_link)

After downloading, place it in: corner_regressor/

## Dataset (Photos Folder)

The `photos/` folder contains the dataset that was fully collected and labeled by us.  
It includes:

- Raw images of the Rubik’s Cube faces  
- `corners.json` for corner regressor labels  
- `labels.json` for sticker classifier labels  

Due to its large size, the `photos/` folder is not hosted directly on GitHub.

You can download the dataset from:

- 📂 [Photos Dataset (Google Drive)](https://drive.google.com/drive/folders/1wKupvvf9FmLMoeyttxi4RfqauMbHN0B0?usp=drive_link)

## Running the Demo

To start the full OpenCV-based pipeline, run:
python run_demo.py

This launches the camera interface and starts the Rubik’s Cube scanning and solving pipeline.

---

## Demo Workflow

1. **Show cube faces**  
   The user shows each face of the Rubik’s Cube to the camera in a specific, predefined order.  
   On-screen instructions guide the user.

2. **Verify face prediction**  
   The system detects the face using the corner regressor and sticker classifier.  
   When the prediction is visually correct, the user presses **`c`** to continue.

3. **Repeat for all faces**  
   Steps 1 and 2 are repeated until all 6 faces of the cube are captured.

4. **Build virtual cube**  
   After all faces are scanned, a virtual Rubik’s Cube representation is constructed inside the code.

5. **Run beam solver**  
   The virtual cube state is sent to the beam solver, which computes the sequence of commutators required to solve the cube.

6. **Output solution**  
   The solver outputs the ordered list of commutators that should be applied to solve the physical Rubik’s Cube.

This provides a complete real-world → virtual → solution pipeline.

---

## Key Features

- Vision-based Rubik’s Cube state acquisition  
- Corner detection using deep learning  
- Sticker color classification via CNN  
- Virtual cube construction  
- Neural commutator-based solver  
- Beam search planning  
- Real-time OpenCV interface  

---

## Authors

- **Ahmet Faruk Acar**  
- **Jiangfan Tang**

Koç University  
Comp411 / Comp511 – Fall 2025
