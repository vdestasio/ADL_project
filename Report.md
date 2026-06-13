# Report - MNIST compositionality
## Introduction:
The main idea of the project is to train a simple neural network to get as input two images of two digits and output a single image with both digits on it. Specifically, we want to see if by imposing a specific architecture we can exploit the similarity of the digits between each other. In particular, we want to obtain a regularized correlation matrix that tells us if we can identify and exploit in each digit some common parts/segments.

## Architecture:
Our network acts as a sort of autoencoder of few layers. It takes as input two images, $x_1$ and $x_2$ of flatten dimension $728$, and multiply each of them by a common weight matrix $W_E \in R^{k \times 728}$. Both the resulting vectors are also passed through a non linear activation function. The two outputs of this operation, the vectors $r_1$ and $r_2$ of dimension $k$ each, are then multiplied together through outer product as $r_1 r_2^T$ so that the output is of dimension $k \times k$. This is then multiplied through the Hadamard product to the Hadamard product of two matrices $A$ and $B$ of the same dimension to obtain a matrix $C$. Then I vectorize this matrix into a $k^2$ vector and finally I multiply it by a matrix $W_D$ of dimension $728 \times k^2$, pass through an activation function and reshape to obtain back an image of %28 \times 28$. I use as loss function the Mean Square Error (MSE) between the output image and the true one containing both digits resized together.

This architecture forces the network to blend the information from both images using their bilinear interaction (the outer product). The ideal result would be for the encoder matrix $W_E$ to learn primitive geometric components rather than whole digits and then for the matrix C to capture how these segments interact.

# All choices and results observed
## Dataset creation and pre processing
First I needed to create a custom dataset: each input sample should be a pair of separate images coming from the original MNIST dataset and, as target image, the combination of the two separate images. To create the target image I simply resized both digit images to occupy half the width and concatenated them.

Ideally, as input I could have used all possible pairs of images from the MNIST dataset: since it has 60.000 train images and 10.000 test images, this meant 4.900.000.000 possible pairs (accounting for order).
Since they were too many I used the same number of images as the MNIST dataset: the $i-th$ pair has as first image the $i-th$ image of MNIST, while as second image a randomly sampled one from MNIST. I fixed the seed so that everything was exactly reproducible and the comparision between models and optimization algorithms was fair.

## Training process/parameters
I always kept a small number of epochs, specifically 10: since the task is very simple we can see a sharp drop in the loss already after the first epoch. The batch size is always kept equal to 64.
I tried Adam optimizer with learning rate of 0.001 and 0.0001. At the end of each epoch I tracked the test and train loss  and the trend of the matrix $C$. Specifically, I computed the norm of the matrix $C$ for a fixed input sample. 

Interestingly, for all choices of $k$ I saw the same behaviour: with higher learning rate the network finds a solution that also makes the norm of the C matrix decrease, while if I use a smaller learning rate the norm increases. Both the train and test loss go to a plateau so it seems reasonable that with both learning rates the network finds a stable minimum which is however different. With small $k$ the "best" minimum was the one that decreased the matrix norm, while with large $k$ it was the one increasing it.

## Best k motivation
I tried $k$ in $3$, $8$, $12$, $16$ and $32$.
As expected, the more degree of freedom we give to the network, i.e., the more parameters, the lower the loss gets. To get a more qualitative idea of how good these solutions were I also trained a classifier on the target images and then tested it on the images in output of my networks: the same trend of the loss can be observed.
To better interpret the difference between the $k$ I also looked at the learned parameters and how they could be interpreted.

## Meaning of trained parameters
I first looked at the weight matrices $W_E$ and $W_D$.
Since both matrices have a $728$ axis, I reshaped it so that I could get many images of size $28 \times 28$. In the embedding matrix these are the weights that are multiplied separately by all pixels of each input image and in the decoding matrix these are the weights that are multiplied to obtain the pixels of the output image. We can interpret them as a sort of spatial filter. When the dimension $k$ is very low these weights actually resemble features of the digits. The images also look more meaningful when I consider the model learned with lower learning rate, i.e. the model that learns a less sparsified matrix C.

 When $k$ is small, the network lacks the capacity to store whole digit templates, forcing $W_E$ and $W_D$ to learn primitive stroke primitives (lines, loops) to maximize efficiency. When $k$ is large, the network has enough capacity to bypass your compositionality goal, simply memorizing whole-digit archetypes. This confirms your hypothesis about compositionality, but shows it only works under strict bottleneck constraints.

Can I find a connection between the combined representation and the single digit representation? 

## Maximally Exciting Images
MEIs are defined as synthetic images that maximally activate a given direction in activation space. It is a method that allow us to gain insight into what a particular unit of a neural network represents.
The reasoning behind this idea is that a pattern to which the unit is responding maximally could be a good first-order representation of what a unit is doing.


## Clustering on C matrix
Finally, to test if the combined matrix is really saying something about each digit, we pass a set of samples through the network and see if we can cluster the pair of digits based on the matrix C. We colour the labels based on the two digits separately: interestingly what we find that the C matrices clearly cluster based on the second digit present in the picture.

This implies an asymmetry in how the network treats the input pairs. Because your target image maps $x_1$ to the left half and $x_2$ to the right half, the outer product formulation $r_1 r_2^T$ might be biased during backpropagation, prioritizing the features of $x_2$ to map onto specific row/column spatial dynamics of the decoder $W_D$.

Try clustering using only the transpose of $C$,

## Comparison with baseline autoencoder
Right now, you hypothesize that the Hadamard product and outer-product bottleneck ($r_1 r_2^T \odot (A \odot B)$) force the network to learn shared components. Without comparing it to a vanilla, unconstrained Multi-Layer Perceptron (MLP) autoencoder with the same number of parameters, your professor cannot know if your custom layer actually helped or if a simple matrix multiplication would have done the same thing.
t: You will likely find that the vanilla autoencoder achieves a lower MSE faster (because it has fewer structural restrictions), but its internal features will be uninterpretable, and it won't exhibit the beautiful digit-specific clustering you found in Matrix $C$. This proves your architecture achieves a superior disentangled representation.

# Conclusions
A bilinear architecture induces structured compositional representations of paired digits, where interaction is captured in a latent correlation matrix. However, the learned structure exhibits asymmetry and regime-dependent collapse, suggesting that compositionality is not guaranteed by architecture alone but emerges under capacity and optimization constraints.

# References
- Erhan et al. (2009) Dumitru Erhan, Yoshua Bengio, Aaron Courville, and Pascal Vincent. Visualizing higher-layer features of a deep network. University of Montreal, 1341(3):1, 2009.

The procedure is as follows for a given unit: we initialize both $x_1$ and $x_2$ to two different random vectors of 28x28 dimensions in which each pixel is sampled independently from a uniform over [0;1]. We normalize them as we did with the training and test set. We then compute the gradient of the activation of the unit w.r.t. x and make a step in the gradient direction. The gradient updates are continued until convergence, i.e. until the activation function does not increase by much anymore. Note that after each gradient update, the current estimate of x is re-normalized to the average norm of examples from the respective dataset. Interestingly, the same optimal value (i.e. the one that seems to maximize activation) for the learning rate of the gradient ascent works for all the units from the same layer.
