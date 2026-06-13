import tensorflow as tf
import numpy as np
from PIL import Image

# Load the TFLite model
interpreter = tf.lite.Interpreter(model_path="model/mask_decoder_hiera_t_512.tflite")
interpreter.allocate_tensors()

# Get input and output details
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

# Preprocess the input image (assuming input image is already loaded as a NumPy array)
def preprocess_image(image_path):
    # Load the image using PIL
    image = Image.open(image_path)
    # Convert image to numpy array and ensure it's RGB
    image = np.array(image.convert('RGB'))
    # Resize the image to (512, 512)
    image_resized = tf.image.resize(image, (512, 512))  # Resize image to 512x512
    image_normalized = image_resized / 255.0  # Normalize to [0, 1]
    # Transpose the dimensions to match (1, 3, 552, 552) -> [batch, channels, height, width]
    image_transposed = np.transpose(image_normalized, (2, 0, 1))  # (3, 552, 552)

    return np.expand_dims(image_transposed, axis=0)  # Add batch dimension: (1, 3, 552, 552)


# Load the image (replace this with your image path)
image_path = 'model/image_870x_64c115824a516.jpg'

# Preprocess the image
input_data = preprocess_image(image_path)

# Set the input tensor
interpreter.set_tensor(input_details[0]['index'], input_data)

# Run inference
interpreter.invoke()

# Get the output tensor
output_data = interpreter.get_tensor(output_details[0]['index'])

# Post-process the output (e.g., mask visualization)
def display_mask(image, mask):
    import matplotlib.pyplot as plt
    # Overlay the mask on the image (adjust the mask size if necessary)
    plt.imshow(image)
    plt.imshow(mask, alpha=0.6)  # Adjust alpha for transparency
    plt.axis('off')
    plt.show()

# Example usage of the mask output
mask = output_data[0]  # Assuming output is a mask
display_mask(input_data[0], mask)  # Pass the original image and the mask
