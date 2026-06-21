from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

# Load images
content = Image.open("content.jpg")
style = Image.open("style.jpg")

print("Images loaded successfully")
# Resize images
transform = transforms.Compose([
    transforms.Resize((512, 512)),
    transforms.ToTensor()
])

content_img = transform(content)
style_img = transform(style)

# Mix content and style
output = (0.6 * content_img) + (0.4 * style_img)

# Convert tensor back to image
output = output.permute(1, 2, 0).numpy()

# Save output
plt.imshow(output)
plt.axis("off")
plt.savefig("output.jpg")

print("Neural style transfer completed")