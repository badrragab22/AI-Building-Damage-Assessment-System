import matplotlib.pyplot as plt
from data import load_data, augmentation

def main():
    train, _, _, class_names = load_data(augment=False)
    images, labels = next(iter(train))
    augmented = augmentation(images, training=True)

    plt.figure(figsize=(12, 9))
    for i in range(min(6, images.shape[0])):
        plt.subplot(6, 2, 2 * i + 1)
        plt.imshow(images[i].numpy().astype("uint8"))
        plt.title("Original - " + class_names[int(labels[i].numpy())])
        plt.axis("off")
        plt.subplot(6, 2, 2 * i + 2)
        plt.imshow(augmented[i].numpy().astype("uint8"))
        plt.title("Augmented - " + class_names[int(labels[i].numpy())])
        plt.axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
