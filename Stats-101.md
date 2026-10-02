
## 1. Central Tendency

There are several measures of central tendency such as Mean, Median and Mode for a given data. We can derive the central tendencies of an example dataset D = {3,4,5,7,8,9,6,3,5,4,4,1,2,2}

### Mean

Mean is calculated by adding all the elements in the the dataset and dividing by the count of numbers. For a population mean it is depicted by the letter (u) and for a sample mean its (x-bar).

### Median
arrange numbers in the dataset in an ascending list and pick the number in the centre

### Mode

Most repeated. There is always one mean and one median but there may be multiple modes.


### Variance

Variance measures how one number in the dataset spread out from its own mean. A measurement of how far each number in a data set is from the mean and thus from every other number in the set. Variance is often depicted by this symbol: σ2
It is calculated by taking the differences between each number in the data set and the mean, squaring the differences to make them positive, and then dividing the sum of the squares by the number of values in the population. Divide by n-1 for a sample.


### Standard Deviation
It is the square root of variance

### Covariance

For e.g. if we need a model to predict exam scores. we can plot hours of study (x) vs exam score (y) for a group of students. 

#### Positive covariance
students who study more than the average hours tend to score higher than the average score

#### Negative Covariance
we could take another example where hours spent playing video games (x) vs exam score (y).
A higher playing time may lead to a lower score than average.

#### Zero Covariance
e.g. Students shoe size (x) vs exam scores (y)

Covariance (x,y) = E [(Xi - X-bar) x (yi - y-bar)] / n-1

If a datapoint (x,y) is such that x and y are both greater than x-bar and y-bar respectively then we multiply two positive numbers which leads to a positive result.
Similarly if x and y are lower than x-bar and y-bar w multiply two negative numbers which leads to a positive result.

Adding up all these numbers gives a positive overall covariance.


If a datapoint (x,y) is such that x might be lower than x-bar and y might be higher than y-bar, then the multiplication yields a negative number. Similarly when x is greater than x-bar and y is lower than y-bar, then again the multiplication yields a negative number.

 The sum of all such negative numbers gives us a negative Covariance. 

Covariance signals the direction (positive or negative) but the number could be arbitrary. For e.g. if height in meters Vs weight in Kg is measured, we get one covariance output. If instead the heights is in cms, the covariance output changes significantly.

Therefore covariance confirms directionality but the number if not much useful.
 

Correlation (Standardising the Relationship)
To fix the unit problem, statisticians created Correlation (specifically, Pearson's Correlation Coefficient, written as r).

Correlation takes the covariance and divides it by the product of standard deviations of both variables.


Because standard deviation also uses the same units as the data, dividing by them completely strips the units away. It leaves us with a pure, standardized number that always falls between -1 and +1.
How to Interpret the Number (r):

• (r = +1): A perfect positive linear relationship. If you plot it, all data points sit perfectly on a straight upward line.

• (r = -1): A perfect negative linear relationship. All points sit perfectly on a straight downward line.

• (r = 0): No linear relationship at all. The points look like a random cloud.

• Value strength: The closer the number is to (+1) or (-1) (e.g., (0.85) or (-0.72)), the stronger and tighter the relationship is. The closer it is to (0) (e.g., (0.15)), the weaker it is.

Going back to our height and weight example: whether you measure height in metres, centimetres, or inches, the correlation (r) will remain exactly the same.

-----------------------
### In the (MSE) mean squared error formula why do we multiply by 2n instead on n the number of data points?

We actually do not multiply by $2n$ in the standard definition of Mean Squared Error (MSE). The standard MSE formula divides only by $n$, the total number of data points:
$$\text{MSE} = \frac{1}{n} \sum_{i=1}^{n} (y_i - \hat{y}_i)^2$$ 

However, you are likely seeing the $2n$ (specifically $\frac{1}{2n}$) in the cost function (or loss function) used during Gradient Descent for machine learning algorithms like linear regression.
Here is exactly why that extra $2$ is added to the denominator:

#### 1. It makes the calculus cleaner

When training a machine learning model, we want to minimize the error using calculus. This involves taking the derivative (the gradient) of the cost function with respect to the model's weights.
According to the power rule in calculus, when you take the derivative of a squared term like $(x)^2$, the exponent $2$ moves to the front:
$$\frac{d}{dx}(x^2) = 2x$$ 

#### 2. The 2s cancel each other out

If our cost function has a $2$ in the denominator ($\frac{1}{2n}$), the $2$ from the derivative and the $2$ in the denominator perfectly cancel each other out:
$$\frac{d}{dx} \left( \frac{1}{2n} (x)^2 \right) = \frac{1}{2n} \cdot 2x = \frac{1}{n}x$$ 
This leaves us with a much cleaner gradient formula without any messy constants left over.

#### 3. It doesn't change the final answer
Multiplying the entire cost function by a constant factor like $\frac{1}{2}$ changes the value of the cost, but it does not change where the minimum occurs. The values of the weights that give you the lowest possible error will be exactly the same whether you divide by $n$ or $2n$.

### How is this calculated

Here is how that cancellation looks in action when you take the partial derivatives to find the minimum.
Let's assume a simple linear regression model where the prediction is $\hat{y}_i = wx_i + b$.

The modified loss function (often called Mean Squared Error Loss or Cost Function) is:
$$J(w, b) = \frac{1}{2n} \sum_{i=1}^{n} ( (wx_i + b) - y_i )^2$$ 

------------------------------

#### 1. Partial Derivative with respect to the weight (w)

To update the weight using gradient descent, we find the partial derivative of the loss function with respect to w. We apply the chain rule:

* Bring the exponent 2 to the front.
* Multiply by the derivative of the inside with respect to w (which is $x_i$).


$$\frac{\partial J}{\partial w} = \frac{1}{\cancel{2}n} \sum_{i=1}^{n} \cancel{2}((wx_i + b) - y_i) \cdot x_i$$ 

This simplifies beautifully to a clean average:


$$\frac{\partial J}{\partial w} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)x_i$$ 

------------------------------

#### 2. Partial Derivative with respect to the bias (b)

We do the exact same thing for the bias. The derivative of the inside with respect to b is just 1.
$$\frac{\partial J}{\partial b} = \frac{1}{\cancel{2}n} \sum_{i=1}^{n} \cancel{2}((wx_i + b) - y_i) \cdot 1$$ 
This simplifies to:
$$\frac{\partial J}{\partial b} = \frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)$$ 

------------------------------

#### Summary of Gradient Descent Updates

Because that 2 cancelled out, your final gradient descent update rules contain no extra constants, making the code cleaner and faster to compute:

* $w = w - \alpha \cdot \frac{1}{n} \sum (\hat{y}_i - y_i)x_i$
* $b = b - \alpha \cdot \frac{1}{n} \sum (\hat{y}_i - y_i)$



Since we are focusing on the mathematics of finding the minima, the choice of using $\frac{1}{2n}$ relies heavily on two foundational math concepts: convexity and first-order optimization.

Here is how the math guarantees that setting these partial derivatives to zero brings you to the absolute best solution.

------------------------------

#### 1. The Loss Function is Strictly Convex

In optimization math, we care deeply about the shape of the function. Because the cost function $J(w, b)$ is a sum of squared linear terms, it forms a convex paraboloid (a bowl shape).

* The Global Minimum: A strictly convex function is guaranteed to have exactly one global minimum and no local minima.
* The Gradient Point: At this absolute lowest point of the bowl, the slope (gradient) in all directions is exactly zero.


#### 2. Analytical Solution vs. Gradient Descent

Because we know the minimum occurs where the partial derivatives equal zero, mathematicians use two primary ways to solve it:

#### Path A: The Analytical Solution (Normal Equations)

If you set the simplified partial derivatives directly to zero, you can solve for $w$ and $b$ exactly using system equations:

$$\frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i)x_i = 0$$ 

$$\frac{1}{n} \sum_{i=1}^{n} (\hat{y}_i - y_i) = 0$$ 

Notice that you can multiply both sides of these equations by $n$. The $n$ vanishes entirely! This proves mathematically that whether you divide by $n$, $2n$, or don't divide at all, the exact values of $w$ and $b$ at the minimum do not change.

#### Path B: Iterative Optimization (Gradient Descent)

If your dataset is too massive to solve analytically, you use Gradient Descent to step down the convex bowl. The gradient vector $\nabla J$ points in the direction of the steepest ascent:

$$\nabla J = \begin{bmatrix} \frac{\partial J}{\partial w} \\ \frac{\partial J}{\partial b} \end{bmatrix} = \begin{bmatrix} \frac{1}{n} \sum (\hat{y}_i - y_i)x_i \\ \frac{1}{n} \sum (\hat{y}_i - y_i) \end{bmatrix}$$ 

By subtracting a small fraction ($\alpha$) of this clean vector from your current weights, you are mathematically guaranteed to march directly toward that single global minimum.





