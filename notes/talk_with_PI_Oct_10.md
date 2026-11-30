# Improvement and Next challanges

## The g*_MLE double crossing
When calculating g*_MLE, some networks show two critical values regarding the MLE=0 crossing. my PI (Oren) and post-doc (Aviv) suggested ideas:

### Matricies are not centered around 0
(PI) The reason is that we get two transitions is that because of finite-N effect, the mean of each realization is not really 0. There's a competition between the mean and variance regarding MLE. 

1. Check existing runs: What are the means of the matricies W0? Is there a correlation between realiation with negetive mean and double-crossing? Or between big abs value means and double-crossing?

2. What happens if we correct the non-zero means (i.e., making w0_corrected = w0 - mean(w0))? How much will it effect the distributions - use kL-divergence?

### Better MLE estimates

(Post-doc) There are better ways to calculate MLE (not the spectrum), for example in Julia's chaos tools. I do not want to re-implement the src code, but we should find better ways to estimate MLE, with better numeric stability.

### Eyeballing data

The double crossing may be due to measurement errors. Gather the data from the double cross realizations so we can see weather its a large difference.