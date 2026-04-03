# FruitVision AI - Image Classifier

A premium image classification tool built with **TensorFlow.js**. This application uses a pre-trained **MobileNet v2** model as a feature extractor and allows you to train a custom neural network head directly in your browser.

## How it Works
1.  **Feature Extraction**: The app loads MobileNet (trained on millions of images) to understand the "features" of an image.
2.  **Custom Training**: Use the "Add Example" buttons to capture snapshots of Apples, Bananas, or Oranges.
3.  **Real-time Prediction**: Once trained, the app will predict the fruit in front of your camera in real-time.

## Setup
1.  Open `index.html` in any modern web browser.
2.  Allow camera access.
3.  Point your camera at a fruit and click the `+` button for its category.
4.  Once you have a few images for each, click **Train Neural Network**.
5.  Watch as the AI starts classifying!

## Tech Stack
-   **Frontend**: HTML5, CSS3 (Glassmorphism), JavaScript (ES6+)
-   **AI Engine**: TensorFlow.js (TFJS)
-   **Architecture**: CNN (Convolutional Neural Network) - Transfer Learning
-   **Design**: Outfit Typography, Bootstrap Icons1
