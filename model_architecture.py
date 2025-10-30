 # import the necessary packages
from keras.models import Sequential
from keras.layers import BatchNormalization,Input, Add, GlobalAveragePooling2D,DepthwiseConv2D, ReLU,Softmax
from keras.layers.convolutional import Conv2D
from keras.layers.convolutional import MaxPooling2D
from keras.layers.core import Activation
from keras.layers.core import Flatten
from keras.layers.core import Dropout
from keras.layers.core import Dense
from keras import backend as K
from keras.models import Model

class SmallerVGGNet:
	@staticmethod
	def build(width, height, depth, classes):
		# initialize the model along with the input shape to be
		# "channels last" and the channels dimension itself
		model = Sequential()
		inputShape = (height, width, depth)
		chanDim = -1

		# if we are using "channels first", update the input shape
		# and channels dimension
		if K.image_data_format() == "channels_first":
			inputShape = (depth, height, width)
			chanDim = 1

					# CONV => RELU => POOL
		model.add(Conv2D(32, (3, 3), padding="same",
			input_shape=inputShape))
		model.add(Activation("relu"))
		model.add(BatchNormalization(axis=chanDim))
		model.add(MaxPooling2D(pool_size=(3, 3)))
		model.add(Dropout(0.25))

				# (CONV => RELU) * 2 => POOL
		model.add(Conv2D(128, (3, 3), padding="same"))
		model.add(Activation("relu"))
		model.add(BatchNormalization(axis=chanDim))
		model.add(Conv2D(128, (3, 3), padding="same"))
		model.add(Activation("relu"))
		model.add(BatchNormalization(axis=chanDim))
		model.add(MaxPooling2D(pool_size=(2, 2)))
		model.add(Dropout(0.25))

		# first (and only) set of FC => RELU layers
		model.add(Flatten())
		model.add(Dense(1024))
		model.add(Activation("relu"))
		model.add(BatchNormalization())
		model.add(Dropout(0.5))

		# softmax classifier
		model.add(Dense(classes))
		model.add(Activation("softmax"))

		# return the constructed network architecture
		return model

class VGG16:
    @staticmethod
    def build(width, height, depth, classes):
        model = Sequential()
        inputShape = (height, width, depth)
        chanDim = -1

        if K.image_data_format() == "channels_first":
            inputShape = (depth, height, width)
            chanDim = 1

        # VGG16 架构
        model.add(Conv2D(64, (3, 3), padding="same", input_shape=inputShape))
        model.add(Activation("relu"))
        model.add(Conv2D(64, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        
        model.add(Conv2D(128, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(Conv2D(128, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        
        model.add(Conv2D(256, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(Conv2D(256, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(Conv2D(256, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        
        model.add(Conv2D(512, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(Conv2D(512, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(Conv2D(512, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(MaxPooling2D(pool_size=(2, 2)))
        
        model.add(Conv2D(512, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(Conv2D(512, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(Conv2D(512, (3, 3), padding="same"))
        model.add(Activation("relu"))
        model.add(MaxPooling2D(pool_size=(2, 2)))

        model.add(Flatten())
        model.add(Dense(4096))
        model.add(Activation("relu"))
        model.add(Dropout(0.5))
        model.add(Dense(4096))
        model.add(Activation("relu"))
        model.add(Dropout(0.5))
        model.add(Dense(classes))
        model.add(Activation("softmax"))

        return model

class ResNet50:
    @staticmethod
    def build(input_shape, classes):
        inputs = Input(shape=input_shape)

        # Initial Conv Layer
        x = Conv2D(64, (7, 7), padding="same", strides=(2, 2))(inputs)
        x = BatchNormalization()(x)
        x = Activation("relu")(x)
        x = MaxPooling2D((3, 3), strides=(2, 2), padding="same")(x)

        # Define bottleneck residual block
        def bottleneck_block(x, filters, stride=1):
            shortcut = x

            # First layer: 1x1 conv
            x = Conv2D(filters, (1, 1), strides=stride)(x)
            x = BatchNormalization()(x)
            x = Activation("relu")(x)

            # Second layer: 3x3 conv
            x = Conv2D(filters, (3, 3), padding="same")(x)
            x = BatchNormalization()(x)
            x = Activation("relu")(x)

            # Third layer: 1x1 conv to match output dimensions
            x = Conv2D(filters * 4, (1, 1))(x)
            x = BatchNormalization()(x)

            # Shortcut connection
            if stride != 1 or shortcut.shape[-1] != filters * 4:
                shortcut = Conv2D(filters * 4, (1, 1), strides=stride)(shortcut)
                shortcut = BatchNormalization()(shortcut)

            x = Add()([x, shortcut])
            return Activation("relu")(x)

        # conv2_x: 1x1, 64 -> 3x3, 64 -> 1x1, 256 (3 blocks)
        x = bottleneck_block(x, 64, stride=1)
        x = bottleneck_block(x, 64)
        x = bottleneck_block(x, 64)

        # conv3_x: 1x1, 128 -> 3x3, 128 -> 1x1, 512 (4 blocks)
        x = bottleneck_block(x, 128, stride=2)
        x = bottleneck_block(x, 128)
        x = bottleneck_block(x, 128)
        x = bottleneck_block(x, 128)

        # conv4_x: 1x1, 256 -> 3x3, 256 -> 1x1, 1024 (6 blocks)
        x = bottleneck_block(x, 256, stride=2)
        x = bottleneck_block(x, 256)
        x = bottleneck_block(x, 256)
        x = bottleneck_block(x, 256)
        x = bottleneck_block(x, 256)
        x = bottleneck_block(x, 256)

        # conv5_x: 1x1, 512 -> 3x3, 512 -> 1x1, 2048 (3 blocks)
        x = bottleneck_block(x, 512, stride=2)
        x = bottleneck_block(x, 512)
        x = bottleneck_block(x, 512)

        # Final layers
        x = GlobalAveragePooling2D()(x)
        outputs = Dense(classes, activation="softmax")(x)

        model = Model(inputs, outputs)
        return model

class ResNet18:
    @staticmethod
    def Conv_BN_Relu(filters, kernel_size, strides, input_layer):
        x = Conv2D(filters, kernel_size, strides=strides, padding='same')(input_layer)
        x = BatchNormalization()(x)
        x = Activation('relu')(x)
        return x

    def residual_block(input_x, filters, strides, flag):
        if flag == 'a':
            x = ResNet18.Conv_BN_Relu(filters, (3, 3), strides, input_x)
            x = ResNet18.Conv_BN_Relu(filters, (3, 3), 1, x)
            y = Add()([x, input_x])
            return y
        elif flag == 'b':
            x = ResNet18.Conv_BN_Relu(filters, (3, 3), strides, input_x)
            x = ResNet18.Conv_BN_Relu(filters, (3, 3), 1, x)
            input_x = ResNet18.Conv_BN_Relu(filters, (1, 1), strides, input_x)
            y = Add()([x, input_x])
            return y

    def build(width, height, depth, classes):
        input_shape = (height, width, depth)
        input_layer = Input(shape=input_shape)
        
        # 第一层
        x = ResNet18.Conv_BN_Relu(64, (7, 7), 2, input_layer)
        x = MaxPooling2D((3, 3), strides=2, padding='same')(x)
        
        # conv2_x
        x = ResNet18.residual_block(x, 64, 1, 'b')
        x = ResNet18.residual_block(x, 64, 1, 'a')
        
        # conv3_x
        x = ResNet18.residual_block(x, 128, 2, 'b')
        x = ResNet18.residual_block(x, 128, 1, 'a')
        
        # conv4_x
        x = ResNet18.residual_block(x, 256, 2, 'b')
        x = ResNet18.residual_block(x, 256, 1, 'a')
        
        # conv5_x
        x = ResNet18.residual_block(x, 512, 2, 'b')
        x = ResNet18.residual_block(x, 512, 1, 'a')
        
        # 最后一层
        x = GlobalAveragePooling2D()(x)
        x = Dense(1024)(x)  # 为了保持与原来的VGGNet架构一致
        x = Activation('relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(0.5)(x)
        x = Dense(classes)(x)
        y = Softmax(axis=-1)(x)
        
        model = Model(inputs=input_layer, outputs=y)
        
        return model

class MobileNetV2:
    @staticmethod
    def _inverted_res_block(input_tensor, filters, expansion_factor, stride):
        in_channels = K.int_shape(input_tensor)[-1]
        x = Conv2D(in_channels * expansion_factor, kernel_size=1, padding='same', use_bias=False)(input_tensor)
        x = BatchNormalization()(x)
        x = ReLU(6.)(x)  # Linear activation with a ceiling at 6 (ReLU6)

        # Depthwise separable convolution
        x = DepthwiseConv2D(kernel_size=3, strides=stride, padding='same', use_bias=False)(x)
        x = BatchNormalization()(x)
        x = ReLU(6.)(x)

        # Linear projection
        x = Conv2D(filters, kernel_size=1, padding='same', use_bias=False)(x)
        x = BatchNormalization()(x)

        if stride == 1 and in_channels == filters:
            x = Add()([x, input_tensor])  # Skip connection (residual)
        return x

    @staticmethod
    def build(width, height, depth, classes):
        input_shape = (height, width, depth)
        input_layer = Input(shape=input_shape)

        # Initial Conv layer
        x = Conv2D(32, kernel_size=3, strides=2, padding='same', use_bias=False)(input_layer)
        x = BatchNormalization()(x)
        x = ReLU(6.)(x)

        # MobileNetV2 structure consists of multiple inverted residual blocks
        x = MobileNetV2._inverted_res_block(x, filters=16, expansion_factor=1, stride=1)   # First block

        # Stage 1: inverted residual blocks
        x = MobileNetV2._inverted_res_block(x, filters=24, expansion_factor=6, stride=2)
        x = MobileNetV2._inverted_res_block(x, filters=24, expansion_factor=6, stride=1)

        # Stage 2
        x = MobileNetV2._inverted_res_block(x, filters=32, expansion_factor=6, stride=2)
        x = MobileNetV2._inverted_res_block(x, filters=32, expansion_factor=6, stride=1)
        x = MobileNetV2._inverted_res_block(x, filters=32, expansion_factor=6, stride=1)

        # Stage 3
        x = MobileNetV2._inverted_res_block(x, filters=64, expansion_factor=6, stride=2)
        x = MobileNetV2._inverted_res_block(x, filters=64, expansion_factor=6, stride=1)
        x = MobileNetV2._inverted_res_block(x, filters=64, expansion_factor=6, stride=1)
        x = MobileNetV2._inverted_res_block(x, filters=64, expansion_factor=6, stride=1)

        # Stage 4
        x = MobileNetV2._inverted_res_block(x, filters=96, expansion_factor=6, stride=1)
        x = MobileNetV2._inverted_res_block(x, filters=96, expansion_factor=6, stride=1)
        x = MobileNetV2._inverted_res_block(x, filters=96, expansion_factor=6, stride=1)

        # Stage 5
        x = MobileNetV2._inverted_res_block(x, filters=160, expansion_factor=6, stride=2)
        x = MobileNetV2._inverted_res_block(x, filters=160, expansion_factor=6, stride=1)
        x = MobileNetV2._inverted_res_block(x, filters=160, expansion_factor=6, stride=1)

        # Stage 6
        x = MobileNetV2._inverted_res_block(x, filters=320, expansion_factor=6, stride=1)

        # Final layers
        x = Conv2D(1280, kernel_size=1, use_bias=False)(x)
        x = BatchNormalization()(x)
        x = ReLU(6.)(x)

        x = GlobalAveragePooling2D()(x)
        x = Dense(classes)(x)
        y = Activation('softmax')(x)

        model = Model(inputs=input_layer, outputs=y)
        return model
    
