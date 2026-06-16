\documentclass{article}
\usepackage{graphicx} % Required for inserting images

\title{Report - MNIST compositionality}
\author{Valeria De Stasio}
\date{June 2026}

\begin{document}

\maketitle

\section{Introduction}
The main idea of the project is to train a simple neural network to get as input two images of two digits and output a single image with both digits on it. Specifically, we want to see if by imposing a specific architecture we can exploit the similarity of the digits between each other. In particular, we want to obtain a regularized correlation matrix that tells us if we can identify and exploit in each digit some common parts/segments.

\section{Architecture}
Our network acts as a sort of autoencoder of few layers. It takes as input two images, $x_1$ and $x_2$ of flatten dimension $728$, and multiply each of them by a shared weight matrix $W_E \in R^{k \times 728}$. Both the resulting vectors are also passed through a non linear activation function. The two outputs of this operation, the vectors $r_1$ and $r_2$ of dimension $k$ each, are then multiplied together through outer product as $r_1 r_2^T$ so that the output is of dimension $k \times k$. This is then multiplied through the Hadamard product to the Hadamard product of two matrices $A$ and $B$ of the same dimension to obtain a matrix $C$. Then I vectorize this matrix into a $k^2$ vector and finally I multiply it by a matrix $W_D$ of dimension $728 \times k^2$, pass through an activation function and reshape to obtain back an image of $28 \times 28$. I use as loss function the Mean Square Error (MSE) between the output image and the true one containing both digits resized together.

This architecture forces the network to blend the information from both images using their bilinear interaction (the outer product). The ideal result would be for the encoder matrix $W_E$ to learn primitive geometric components rather than whole digits and then for the matrix C to capture how these segments interact.

\section{All choices and parameters analysis}
\subsection{Dataset creation and pre processing}
First I needed to create a custom dataset: each input sample should be a pair of separate images coming from the original MNIST dataset and, as target image, the combination of the two separate images. To create the target image I simply resized both digit images to occupy half the width and concatenated them.

Ideally, as input I could have used all possible pairs of images from the MNIST dataset: since it has 60.000 train images and 10.000 test images, this meant 4.900.000.000 possible pairs (accounting for order).
Since they were too many I used the same number of images as the MNIST dataset: the $i-th$ pair has as first image the $i-th$ image of MNIST, while as second image a randomly sampled one from MNIST. I fixed the seed so that everything was exactly reproducible and the comparison between models and optimization algorithms was fair.

\subsection{Training process/parameters}
I always kept a small number of epochs, specifically 10: since the task is very simple fornmost models we can see a sharp drop in the loss already after the first two epochs. The batch size is always kept equal to 64.
I tried Adam optimizer with learning rate of 0.001 and 0.0001. At the end of each epoch I tracked the test loss, train loss and the trend of the matrix $C$. Specifically, I computed the norm of the matrix $C$ for a fixed input batch (which was taken from the test loader). 

Interestingly, for all choices of $k$ I saw the same behaviour: with higher learning rate the network finds a solution that also makes the norm of the C matrix decrease, while if I use a smaller learning rate the norm increases. The weights appear instead much higher in value for the network that learns a small matrix norm. Both the train and test loss go to a plateau so it seems reasonable that with both learning rates the network finds a stable minimum which is however different. With small $k$ the "best" minimum was the one that decreased the matrix norm, while with large $k$ it was the one increasing it.

 A higher learning rate allow for more exploration of the loss landscape and thus leads to a more regularized solution (probably thanks to the implicit bias of the Hadamard product). Instead, a small learning rate leads to a solution that is similar in loss value but that is much closer to the original weight initialization (as can be deduced by the encoder weights remaining very small).

\subsection{Best k motivation}
I tried $k$ in $3$, $8$, $12$, $16$ and $32$.
As expected, the more degree of freedom we give to the network, i.e., the more parameters, the lower the loss gets. To get a more qualitative idea of how good these solutions were I also trained a classifier on the target images and then tested it on the images in output of my networks: the same trend of the loss can be observed, higher k leads to better performances.
To better interpret the difference between the $k$ I also looked at the learned parameters and how they could be interpreted.

\subsubsection{Meaning of trained parameters}
I first looked at the weight matrices $W_E$ and $W_D$.
Since both matrices have a $728$ axis, I reshaped it so that I could get many images of size $28 \times 28$. We can interpret them as a sort of spatial filter. When the dimension $k$ is very low these weights actually resemble features of the digits. The images also look more meaningful when I consider the model learned with lower learning rate, i.e. the model that learns a less sparse matrix C.

It is also worth to notice that the weights magnitude is significantly higher in the models learned with higher learning rate. This lead to the conclusion that the model are always balancing the information: if the matrices A and B are very sparse then the encoding weights must be higher to compensate for the information missing.

 
\subsection{Maximally Exciting Images}
MEIs are defined as synthetic images that maximally activate a given direction in activation space. It is a method that allow us to gain insight into what a particular unit of a neural network represents.
The reasoning behind this idea is that a pattern to which the unit is responding maximally could be a good first-order representation of what a unit is doing.

I froze my network with k equal to 8 and used gradient descent in the input space to find the maximally exciting images for specific components of the matrix C. For some of them I specifically obtained some images resembling strokes of digits.


\subsection{Clustering on C matrix}
Finally, to test if the combined matrix is really saying something about each digit, we pass a set of samples through the network and see if we can cluster the pair of digits based on the matrix C. Unfortunately, by applying kmeans and then plotting the first two principal components based on UMAP, no clear clusters are found. However, it is still interesting how vectors that are close together often corresponds to digits that have at least one digit in common or that have similar shape.

As a final study of compositionality, I also gave to the trained network images with only one digit and a black image as second digit. Then I added the resulting C vector to the C vectors of normal two-digits inputs and plotted them together with UMAP. What we can see is that these new C vectors are often plotted near the vectors corresponding to images that had exactly that digit as first digit. This can be further proof that, though a complete clustering based on only C is not possible, the C matrix has learned to distinguish the presence of two parts in the digit!

\section{Conclusions}
A bilinear architecture seems to introduce structured compositional representations of paired digits, where interaction is captured in a latent correlation matrix. However, the learned structure exhibits regime-dependent collapse, suggesting that compositionality is not guaranteed by architecture alone but emerges under capacity and optimization constraints.

\section{References}
- Erhan et al. (2009) Dumitru Erhan, Yoshua Bengio, Aaron Courville, and Pascal Vincent. Visualizing higher-layer features of a deep network. University of Montreal, 1341(3):1, 2009.

\end{document}
