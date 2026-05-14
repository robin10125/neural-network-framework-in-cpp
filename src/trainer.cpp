#include <stdexcept>
#include <utility>
#include "trainer.h" //includes the other classes



namespace nn {

/**
 * @brief trainer constructor
 *
 * @brief trainer gets init with forward and backward functions, contains epoch and optimizer and loss 
 *
 * @briefregisters all parameters with the optimizer.
 *
 *  @param forwardFn: forward pass
 * @param backwardFn: gradients
 * @param parameters: this is a list of all model params
 * @param optimizer: instance for the optimizer
 * @param loss: instance for loss
 * @param epochs: training epochs
 * @param targetFn: target variables generated from input
 *
 * @throws invalid argument if epochs <= 0 or if forwardFn is empty
 */
Trainer::Trainer(ForwardFn forwardFn,BackwardFn backwardFn,const std::vector<Parameter*>& parameters,Optimizer& optimizer,Loss& loss,int epochs,TargetFn targetFn): forwardFn_(std::move(forwardFn)),backwardFn_(std::move(backwardFn)),targetFn_(std::move(targetFn)),parameters_(parameters),optimizer_(optimizer),loss_(loss),epochs_(epochs) {

	//see if epochs are valid
    	if(epochs_ <= 0) {
        	throw std::invalid_argument("Trainer: epochs must be positive");
    	}
	
	//see if forward func works/exists
    	if(!forwardFn_) {
        	throw std::invalid_argument("Trainer: forward function must be valid");
    	}
	
	//register params w/ optimizer
    	std::size_t iter =0;
    	const std::size_t total = parameters_.size();

	//iter through paramters
    	while(iter < total) {
		//only add valid paramters
        	Parameter* param = parameters_[iter];

        	if(param !=  nullptr){
            		optimizer_.add_parameter(*param);
        	}

       		 ++iter; //move to next parameter
    	}
}


/**
 * @brief Prepares dataset before training or validation.
 *
 * Loads data, optionally shuffles it, and resets iteration state.
 *
 * @param dataLoader  DataLoader instance.
 * @param shuffle     Whether to shuffle dataset.
 */
void Trainer::prepareData(DataLoader& dataLoader,bool shuffle) {
	//load the dataset
    	dataLoader.load_data();
	
	//shuffle data if needed
    	if(shuffle){
        	dataLoader.shuffle_data() ;
    	}
	//reset dataloader for next time
    	dataLoader.reset();
 }	

/**
 *@brief does a full training loop over params and data
 * @brief iterates over batches/epochs, updates optimizer and loss and computes forward/backward passes
 *
 * @brief tarcking metrics such as average training loss and #  of batches
 *
 * @param dataLoader: this provides the batches of data for training
*
 */
void Trainer::train(DataLoader& dataLoader) {
	int epoch =0;
    	prepareData(dataLoader, true); //loads data (shuffles too)

    	
	//iter through epochs
    	while(epoch<epochs_) {
		
		//reset data each epoch
        	dataLoader.reset();

        	float epochLoss = 0.0f;
        	int batchCount = 0;
		
		
        	while(!dataLoader.epoch_done()) {
			
			//get input batch, forward pass, and target
            		Tensor batch = dataLoader.get_next_batch(); 
            		Tensor target = targetFn_(batch);
            		Tensor prediction = forwardFn_(batch);
			
			//compute the loss
            		Tensor currentLoss = loss_.compute(prediction, target);

            		loss_.backward();

            		std::shared_ptr<Tensor> predictionGrad = loss_.get_input_grad(); //output gradient
			

			//backward step
            		if(predictionGrad != nullptr && backwardFn_) {
                		backwardFn_(*predictionGrad);
            		}

            		update_weights(); //optimizer step

            		epochLoss += currentLoss.item();
            		++batchCount;
        	}
		//this will comput avg metrics
        	if(batchCount > 0) {

            		float avgLoss =epochLoss / static_cast<float>(batchCount);

            		metrics_["train_loss"] = avgLoss;
            		metrics_["epochs_completed"] =
                	static_cast<float>(epoch + 1);
            		metrics_["batches_last_epoch"] =
                	static_cast<float>(batchCount);

            		if (avgLoss < 0.01f) {
                		metrics_["status"] = 1.0f;
            		} else {
                		metrics_["status"] = 0.0f;
            		}
        	}

        	++epoch; //iter to next epoch
    	}
}



/**
* @brief validates data (inference mode)
*
* 
*
* @param dataLoader DataLoader providing validation data
*
*
 */
void Trainer::validate(DataLoader& dataLoader){
	float validationLoss = 0.0f;
    	int batchCount = 0;
	//remove gradients (not implemented yet)
    	//InferenceMode guard; 

    	prepareData(dataLoader,false); //no shuffle

    
	//iterate through batchs
    	for(; !dataLoader.epoch_done(); ) {
		
		//create input, target, and forward pass (pred)
        	Tensor batch = dataLoader.get_next_batch();
        	Tensor target = targetFn_(batch);
        	Tensor prediction = forwardFn_(batch);
		
		//get the loss
        	Tensor currentLoss = loss_.compute(prediction, target);
		
		//accumulate loss
       	 	validationLoss += currentLoss.item();
        	++batchCount;
    	}
	
	//next,  store validation metrics
    	if(batchCount > 0) {
        	metrics_["validation_loss"] = validationLoss / static_cast<float>(batchCount);
		metrics_["validation_batches"] = static_cast<float>(batchCount);
    	}
}


/**
 * @brief clears all metrics
 */
void Trainer::clear_metrics() {
    	metrics_.clear();
}

/**
 * @brief Returns trainer parameter list.
 *
 * @return Vector of tracked parameters.
 */
const std::vector<Parameter*>& Trainer::parameters() const {
    	return parameters_;
}

/**
 * @brief this func returns the # of epochs
 *
 * @return # of epochs
 */
int Trainer::epochs() const {
    	return epochs_ ;
}

/**
 * @brief this method will set the number of epochs
 *
 * @param epochs new epoch # count
*
*
 * @throwsinvalid_argument if epochs <= 0
 */
void Trainer::setEpochs(int epochs) {

    	if(epochs <= 0) {
        	throw std::invalid_argument("Trainer::set_epochs: epocchs must be positive ");
    	}

    	epochs_ = epochs;
}

/**
 * @brief save parameters of the model to disk, and use serialzation class to keep weights
 *
 * @param path output file path
 */
void Trainer::checkpoint(const std::string& path) {
    	Serialization::save(path,parameters_);
}

/**
 * @brief load param,ters from disk (file), serialziation class will restore the weights
 *
 *
 * @param path Input file path
 */
void Trainer::loadCheckpoint(const std::string& path) {
    	Serialization::load(path,parameters_);
}

/**
 * @brief update model parameters, Performs optimizer step, clears gradients
 *
 */
void Trainer::update_weights() {
    	optimizer_.step();
    	optimizer_.zero_grad();
}

/**
 * @brief reset the trainer state, clear any stored metrics or gradients (zero optimizer grad)
 *
 */
void Trainer::resetTrainingState() {
    	metrics_.clear();
    	optimizer_.zero_grad();
}

/**
 * @brief this method will return all trained metrics
 *
 * @return map of metrics connected to vals
 */
const std::map<std::string, float>& Trainer::metrics() const {
    	return metrics_;
}

/**
 * @brief Retrieve an specific metric value
 *
 * @param key Metric name
 *
 * @return specific metric value
 *
 * @throws _of_range if metric does not exist.
 */
float Trainer::get_metric(const std::string& key) const {

    	auto iter = metrics_.find(key);

    	if(iter== metrics_.end()) {
        	throw std::out_of_range("Trainer::get_metric: metric not found");
    	}

    	return iter->second;
}

/**
 * @brief this method will check if a method exists
 *
 * @param key Metric name
 *
  *
 * @return true if metric exists, otherwise will return false
 */
bool Trainer::hasMetric(const std::string& key) const {
    	bool result = metrics_.find(key) != metrics_.end();
    	return result;
}


}//namespace nn