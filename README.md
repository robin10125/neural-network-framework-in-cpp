This project implements a simple neural network library in C++ that can be used to build, train and run neural network models.

To see the demo training a model to classify handwritten digits, download the MNIST dataset from https://www.kaggle.com/datasets/hojjatk/mnist-dataset?resource=download and place the IDX files in a directory named MNIST in the root directory of this project.  Then run the following command:
```
  g++ -std=c++17 -O2 -Isrc \
    mnist_demo.cpp src/tensor.cpp src/parameter.cpp \
    src/linear_layer.cpp src/relu_layer.cpp src/loss.cpp \
    src/optimizer.cpp src/dataloader.cpp src/serialization.cpp \
    src/trainer.cpp src/inference_mode.cpp \
    -o mnist_demo

  ./mnist_demo
```

You can define a model to use in training like so:
```
    LinearLayer fc1(784, 128);
    ReLULayer relu1;
    LinearLayer fc2(128, 64);
    ReLULayer relu2;
    LinearLayer fc3(64, 10);
    CrossEntropyLoss loss;
    Optimizer adam(0.003f, 0.9f, 0.999f);

    // store parameters
    std::vector<Parameter*> params;
    for (Parameter* p : fc1.parameters()) params.push_back(p);
    for (Parameter* p : fc2.parameters()) params.push_back(p);
    for (Parameter* p : fc3.parameters()) params.push_back(p);

    // construct forward and backward passes
    Tensor last_logits;
    auto fwd = [&](const Tensor& batch) -> Tensor {
        Tensor x = extract_inputs(batch);
        last_logits = fc3.forward(relu2.forward(fc2.forward(relu1.forward(fc1.forward(x)))));
        return last_logits;
    };

    auto bwd = [&](const Tensor& grad) {
        last_logits.backward(grad);
    };
```



