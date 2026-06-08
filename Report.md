# Summary
## Idea:
Train a simple neural network to get as input two images of two digits and output a single image with both digits on it. See if by imposing a certain architecture we exploit the similarity of the digits within each other. In particular, we want to obtain a regularized correlation matrix that tells us if we can identify in each digit some common parts/segments.


## Architecture:
Create an autoencoder of one layer that takes two images, $x_1$ and $x_2$ of dimensions $d^2$, and multiply each of them by the same weight matrix $w \in R^{k \times d^2}$. For each of them input them also into a non linear activation function. The two outputs of this operation, $r_1$ and $r_2$, are then multiplied together as $r_1 r_2^T$ so that the output is of dimension $k \times k$. It is then multiplied through the Hadamard product to the Hadamard product of two matrices $A$ and $B$ of the same dimension to obtain a matrix $C$. Then finally I vectorize this matrix into a $k^2$ vector and finally I multiply by a matrix $W$ of dimension $d^2 \times k^2$ and pass through an activation function to obtain back an image of dimension $d^2$ which by loss function, should be the summed image of the two digits.

## Parameters to study:
- Look at the weight matrices $W_E$ and $W_D$
- Plot C and its norm as the training steps pass
- Find the Maximally Exciting Images (MEIs) for the matrix C
- Fine tuning of dimension k
- Clustering based on the C matrix of each pair of image

# All choices and steps

## Training process/parameters
- choice of optimizer
- number of epochs
- learning rate

## Maximally Exciting Images
MEIs are defined as synthetic images that maximally activate a given direction in activation space. It is a method that allow us to gain insight into what a particular unit of a neural network represents.
The reasoning behind this idea is that a pattern to which the unit is responding maximally could be a good first-order representation of what a unit is doing.

The procedure is as follows for a given unit: we initialize both $x_1$ and $x_2$ to two different vectors of 28x28 dimensions in which each pixel is sampled independently from a uniform over [0;1]. We normalize them as we did with the training and test set. We then compute the gradient of the activation of the unit w.r.t. x and make a step in the gradient direction. The gradient updates are continued until convergence, i.e. until the activation function does not increase by much anymore. Note that after each gradient update, the current estimate of x is re-normalized to the average norm of examples from the respective dataset. Interestingly, the same optimal value (i.e. the one that seems to maximize activation) for the learning rate of the gradient ascent works for all the units from the same layer.

## Meaning of trained parameters

Can I find a connection between the combined representation and the single digit representation? is the combined matrix really saying something about each digit?

## Best k motivation


## Clustering on C matrix


# References
- Erhan et al. (2009) Dumitru Erhan, Yoshua Bengio, Aaron Courville, and Pascal Vincent. Visualizing higher-layer features of a deep network. University of Montreal, 1341(3):1, 2009.