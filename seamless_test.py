from PIL import Image

img = Image.open("/home/user1/indian-dataset-model/generated_images/textile_pattern_1.png")
w, h = img.size

canvas = Image.new("RGB", (w*3, h*3))
for i in range(3):
    for j in range(3):
        canvas.paste(img, (i*w, j*h))

canvas.save("/home/user1/indian-dataset-model/seamless_test_3x3.png")
print("✅ Seamless tiling test completed.")
