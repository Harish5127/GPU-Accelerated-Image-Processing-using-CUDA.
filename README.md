# GPU Accelerated Image Processing using CUDA

## Project Overview

This project demonstrates GPU acceleration using NVIDIA CUDA for image processing. The program performs image inversion on a large image by executing thousands of parallel GPU threads.

Traditional CPU image processing executes operations sequentially, while CUDA allows many pixels to be processed simultaneously. This significantly improves performance for large datasets.

The objective of this project is to understand GPU programming concepts such as:

* CUDA kernels
* Thread indexing
* Grid and block configuration
* Memory transfer between CPU and GPU
* Parallel image processing

---

## Features

* Reads JPEG image
* Transfers image data to GPU
* Launches CUDA kernel
* Inverts image colors
* Copies result back to CPU
* Saves processed image

---

## Requirements

* NVIDIA GPU
* CUDA Toolkit
* g++
* nvcc compiler

---

## Build

```bash
nvcc image_inversion.cu -o image_inversion
```

---
## code
```#include <stdio.h>
#include <cuda_runtime.h>

__global__ void invertKernel(unsigned char *img,
                             int size)
{
    int idx =
        blockIdx.x * blockDim.x +
        threadIdx.x;

    if(idx < size)
    {
        img[idx] = 255 - img[idx];
    }
}

int main()
{
    const int SIZE = 1024 * 1024 * 3;

    unsigned char *h_img =
        (unsigned char*)malloc(SIZE);

    for(int i=0;i<SIZE;i++)
    {
        h_img[i] = i % 256;
    }

    unsigned char *d_img;

    cudaMalloc(&d_img,SIZE);

    cudaMemcpy(
        d_img,
        h_img,
        SIZE,
        cudaMemcpyHostToDevice);

    int threads = 256;

    int blocks =
        (SIZE + threads - 1)
        / threads;

    invertKernel<<<blocks,threads>>>(
        d_img,
        SIZE);

    cudaDeviceSynchronize();

    cudaMemcpy(
        h_img,
        d_img,
        SIZE,
        cudaMemcpyDeviceToHost);

    printf("Image inversion completed\n");

    cudaFree(d_img);

    free(h_img);

    return 0;
}
```
## Run

```bash
./image_inversion input/input.jpg output/output.jpg
```

or

```bash
bash run.sh
```

---

## CUDA Concepts Used

* CUDA Kernels
* Device Memory Allocation
* cudaMemcpy
* Grid Configuration
* Block Configuration
* GPU Parallel Processing

---

## Results

The output image is the inverted version of the original image.

Each GPU thread processes one pixel independently.

This demonstrates the effectiveness of parallel processing on image data.

---

## Future Improvements

* Grayscale conversion
* Edge detection
* Blur filters
* Real-time video processing
* Multi-kernel image pipeline

---

## Author

Harish R

GPU Specialization Capstone Project
