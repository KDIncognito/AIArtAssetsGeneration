# Scope
## Core compoenents
### whole picture generation
I need a system that can generate high quality, royalty-free 2D game assets using AI.
The system should be able to generate assets in various art styles, including painterly art, cartoon, and realistic. These details will be available in the user prompt.
Based on the user input, the system should generate a full picture, that can be used as a game asset or sprite.

### layer separation
I need the system to separate various layers into different images on chroma-key for later processing.
The system must must be able to ingest previously generated images and separate them into different layers.
Use this hex code for chroma key background: #00ff00

### user interface
I expect this system to have a user interface, upload sample images, take input prompts, art style descriptions from the user and generate one or more images based on the input prompts and art style.
Have options to select one or more images from the generated images and separate them into different layers.
Save the original image(s) and separated layers for later use with a unique naming convention.
Example: Original_image.jpg layer1.png layer2.png layer3.png

### chroma key management
For the layer separation process, I need to be able to be able to remove the chroma key color and replace it with a transparent background.
The hex code to look for :  #00ff00
This colour needs to be dropped from all layers to 100%.

## UI Requirements
### Identity management
This application needs a slick and simple UI
Scope is limited to generation of primary art assets, and separating the various layers into individual images.
Ability to read / write files from local directory.
Utilize google .js token file to run gemini models.
Ability to pick and choose various image generation models accessible to the user / user token.
Ability to put in prompts, upload sample / reference images.
Ability to choose aspect ratios, resolution and other settings, whatever are applicable for the image generation models chosen on the UI.
Ability to start and cancel the image generation process.
Displaying the images generated in the first phase, along with the options to select one or more images for the next phase of layer separation.
All of these features must be available in a single page, with a vertical scrolling layout.
Avoid usage of horizontal scroll at all times.

## env variables
An .env file must contain the path to the user's google .js token file.
Other than that, no other env variables are required.

## other requirements
Error handling: Alert the user if the .js token file is not found. Can't proceed without fixing this issue.
