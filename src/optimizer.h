// optimiser .h


#pragma once

// include other classes
#include "parameter.h"
#include "tensor.h"

#include <vector>
#include <cstdint>
#include <cstdint>
#include <unordered_map>

namespace nn{

class Optimizer{ //class init

public:

	/**
 	 * @brief Constructor
 	 *
 	 * learningRate = step size when updating parameters
 	 * beta1 = decay rate for first estimate
 	 * beta2 = decay rate for second estimate
 	 *
 	 */
	
	//use standard ADAM algo values
	Optimizer(float learningRate = 1e-3f,float beta1 = 0.9f,float beta2 = 0.999f);


	/**
 	 * @brief Add parameters, registers params so optimizer can update while training occurs
 	 *
 	 */
	void add_parameter(Parameter& param);
	void add_parameters(const std::vector<Parameter*>& params );

	/**
 	 * @brief Optimizer step, update params using stored gradients
 	 *
 	 */
	void step();


	/**
 	 * @brief Zero gradient, this clears all the gradients after each opt step
 	 *
 	 */
	void zero_grad();

//priv funcs
private:

	/**
 	 * @brief optimizer state
 	 *
 	 * 
 	 * using tensors ,each parameter stores:
 	 * m = first estimate
 	 * v = second estimate
	 *
 	 */
	struct OptimizerState {
		Tensor m;
		Tensor v;
	};

	//vars
	float learningRate_;
	float beta1_;
	float beta2_;
	i64 timestep_;
	std::vector<Parameter*> parameters_;
	std::unordered_map<Parameter*, OptimizerState> state_;


	/**
 	 * @brief Get optimizer state, return buffer for each param,
 	 * @brief init buffers if the parameter is the used for hte first time
 	 * @param param parameter to retrieve state for
 	 * @return OptimizerState reference
 	 */
	OptimizerState& get_or_create_state_(Parameter& param);

};


} // name space
