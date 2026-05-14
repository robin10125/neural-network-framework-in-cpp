#pragma once
#include <functional>
#include <map>
#include <string>
#include <vector>

//includes all the classes
#include "tensor.h"
#include "parameter.h"
#include "optimizer.h"
#include "loss.h"
#include "dataloader.h"
#include "serialization.h"



namespace nn {

/**
 * @class Trainer
 *
 * @brief trainer will manage a full training loop
 * @brief trainer gets init with forward and backward functions, contains epoch and optimizer and loss
 * @brief trainer stores metrics, parameters
 */
class Trainer{

public:

	/**
 	 * @brief function for forward pass
 	 * @param tensor input batch
 	 * @return prediction tensor
 	 */
	using ForwardFn = std::function<Tensor(const Tensor&)>;

	/**
 	 * @brief function for backward pass
 	 * @param tensor gradient from loss
 	 */
	using BackwardFn =  std::function<void(const  Tensor&)>;

	/**
 	 * @brief function type for target generations
 	 * @param Tensor input batch
 	 * @return target tensors
 	 */
	using TargetFn = std::function<Tensor(const Tensor&)>;


	/**
 	 * @brief constructor for trainer
 	 *
 	 * @brief trainer init with forward and backward func, epoch and optimizer and loss, in addition registers all parameters with the optimizer
 	 *
 	 *
 	 * @param forwardFn forward pass
 	 * @param backwardFn gradient
 	 * @param parameters list of all model params
 	 * @param optimizer instance for optimizer
 	 * @param loss instance for loss
 	 * @param epochs training epochs
 	 * @param targetFn target variables generated from input
 	 *
 	 * @throws invalid_argument if epochs <= 0 or iff forwardFn is empty
 	 */
	Trainer(ForwardFn forwardFn,BackwardFn backwardFn,const std::vector<Parameter*>& parameters,Optimizer& optimizer, Loss& loss,int epochs,TargetFn targetFn = [](const Tensor& batch) { return batch; });


	/**
 	 * @brief prep dataset for training by loading, shuffling (sometimes), and resetting iteration states
 	 * @param dataLoader DataLoader instance
 	* @param shuffle Whether to shuffle dataset
 	 */
	void prepareData(DataLoader& dataLoader,bool  shuffle);


	/**
 	 * @brief completes a training loop over the data, through batches/epochs. Update loss gradients and optimizer through forward and back pass
 	 * @brief track metrics such as average training loss and # of batches thorughout
 	 *
 	 * @param dataLoader batches of data for training
 	 */
	void train(DataLoader& dataLoader);


	/**
 	 * @brief validates data (inference mode)
 	 *
 	 * @param dataLoader DataLoader providing validation data
 	 */
	void validate(DataLoader& dataLoader);


	/**
 	 * @brief clears all metric
 	 */
	void clear_metrics();


	/**
 	 * @brief this method returns parameter lists
 	 *
 	 * @return a vector of trained params
 	 */
	const std::vector<Parameter*>& parameters() const;


	/**
 	 * @brief this func returns the # of epochs
 	 *
 	 * @return # of epochs
 	 */
	int epochs() const;


	/**
 	 * @brief this method will set the number of epohs
 	 *
 	 * @param epochs new epoch # count
 	 *
 	 * @throws std::invalid_argument if epochs <= 0
 	 */
	void setEpochs(int epochs);


	/**
 	 * @brief save parameters of the model to disk, and use serialization class to keep weights
 	 *
 	 * @param path output file path
 	 */
	void checkpoint(const std::string& path);


	/**
 	 * @brief load parameters from disk (file), serialization class will restore the weights
 	 *
 	 * @param path Input file path
 	 */
	void loadCheckpoint(const std::string& path);


	/**
 	 * @brief update model parameters, performs optimizer step, clears gradients
 	 */
	void update_weights();


	/**
 	 * @brief reset the trainer state, clear any stored metrics or gradients (zero optimizer grad)
 	 */
	void resetTrainingState();


	/**
 	 * @brief this method will return all trained metrics
 	 * @return map of metrics connected to vals
 	 */
	const std::map<std::string, float>& metrics() const;


	/**
 	 * @brief Retrieve a specific metric value
 	 *
 	 * @param key Metric name
 	 * @return specific metric value
 	 *
 	 * @throws out_of_range if metric does not exist
 	 */
	float get_metric(const std::string& key) const;


	/**
 	 * @brief this method will check if a metric exists
 	 * @param key Metric name
 	 * @return true if metric exists, otherwise will return false
 	 */
	bool hasMetric(const std::string& key) const;

//priv funcs
private:
	//optimizer instance
	Optimizer& optimizer_;
	//forward function
	ForwardFn forwardFn_;

	//backward function
	BackwardFn backwardFn_;

	//target generate function
	TargetFn targetFn_;

	//model params
	std::vector<Parameter*> parameters_;

	//tracked metrics
	std::map<std::string, float> metrics_;

	//loss instances
	Loss& loss_;

	//training epochs
	int epochs_;

	
  };

}  //namespace  nn