from tensorflow.keras.layers import *
from tensorflow.keras.models import Model
from tensorflow.keras.regularizers import l2

def mini_xception(input_shape=(48,48,3), num_classes=7):
    
    input_img = Input(input_shape)
    x = Conv2D(8, (3,3), strides=1, padding="same")(input_img)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    # Downsample
    residual = Conv2D(16, (1,1), strides=2, padding="same")(x)

    x = SeparableConv2D(16, (3,3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = SeparableConv2D(16, (3,3), padding="same")(x)
    x = BatchNormalization()(x)

    x = MaxPooling2D((3,3), strides=2, padding="same")(x)
    x = add([x, residual])
    x = Activation("relu")(x)

    # Further down
    residual = Conv2D(32, (1,1), strides=2, padding="same")(x)

    x = SeparableConv2D(32, (3,3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)
    x = SeparableConv2D(32, (3,3), padding="same")(x)
    x = BatchNormalization()(x)

    x = MaxPooling2D((3,3), strides=2, padding="same")(x)
    x = add([x, residual])
    x = Activation("relu")(x)

    # Final layers
    x = Conv2D(64, (3,3), padding="same")(x)
    x = BatchNormalization()(x)
    x = Activation("relu")(x)

    x = GlobalAveragePooling2D()(x)
    x = Dense(num_classes, activation="softmax")(x)

    return Model(input_img, x)
