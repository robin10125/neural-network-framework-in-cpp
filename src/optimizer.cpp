#include "optimizer.h"

#include <cmath>
#include <stdexcept>

namespace nn{

/**
 * @class Optimizer
 *
 * @brief implements the ADAM (update) optimization algorithm, updates NN params using gradients
 * @brief  adaptive learning rates per parameter
 *
 * ADAM maintains two moving averages:
 *  - first moment = m: running average of gradients
 *  - second moment = v: running average of squared gradients
 *
 * update rules ADAM:
 *   m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
 *   v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
 *
 * bias corrections:
 *   m = m_t / (1- beta1^t)
 *   v = v_t / (1- beta2^t)
 *
 * parameter update:
 *   theta = theta - lr*m / (sqrt(v) + epsilon )
 *
 * 
 */


/**
 * @brief constructs the optimizer
 *
 * initializes learning rate and beta values for ADAM.
 *
 * @param learningRate step size for parameter updates
 * @param beta1 decay rate for first moment estimate
 * @param beta2 decay rate for second moment estimate
 *
 * @throws std::invalid_argument if parameters are invalid
 */

Optimizer::Optimizer(float learningRate,float beta1,float beta2) : learningRate_(learningRate),beta1_(beta1),beta2_(beta2),timestep_(0){
	// test parameters, and do throws
	if(learningRate_ <= 0)
        	throw std::invalid_argument("learning rate must be positive ");

    	if (beta1_ < 0 || beta1_ >= 1)
        	throw std::invalid_argument("invalid beta1");

    	if(beta2_ < 0 || beta2_ >=1)
        	throw std::invalid_argument("invalid beta2 ");
}


/**
 * @brief adds a single parameter to optimizer, this func registers a trainable param so it can be 
 * updated during a step
  *
 * @param param the parameter to register
 */
void Optimizer::add_parameter(Parameter& param){
	parameters_.push_back(&param);
}

/**
 * @brief adds multiple parameters to optimizer, register valid params from a given list
 *
 * @param params vector of parameter pointers
 */
void Optimizer::add_parameters(const std::vector<Parameter*>& params) {
	for (Parameter* param : params) {

        	if (param != nullptr) {
            		parameters_.push_back(param);
    		}
	}
}


/**
 * @brief clears gradient for all params
 *
 *reset gradients after every optimization step, so that next iter has new grad values
 */

void Optimizer::zero_grad() {

    	for(Parameter* param : parameters_) {

        	if(param) { param->zero_grad();}
            		
    }
}


/**
 * @brief performs one optimization step, updates each param using ADAM rules (based on gradients)
 * @brief !! skip over parameters that cannot be trained or dont have gradients
 */
void Optimizer::step() {

    	++timestep_; // time

    	float beta1Pow = std::pow(beta1_, static_cast<float>(timestep_));
    	float beta2Pow = std::pow(beta2_, static_cast<float>(timestep_));

    	for(Parameter* param : parameters_){

        	if(!param || !param->trainable())
            		continue;

        	auto gradPtr = param->grad();

        	if(!gradPtr)
            		continue;

        	Tensor& p = param->data();
        	const Tensor& g = *gradPtr;

        	p.ensure_contiguous_or_throw("opt step");
        	g.ensure_contiguous_or_throw("opt step ");

        	OptimizerState& state = get_or_create_state_(*param);
	
		//vars	
		const i64 n = p.numel();
        	float* pData = p.data();
        	const float* gData = g.data();
        	float* mData = state.m.data();
        	float* vData = state.v.data();

        

        	for(i64 i= 0; i < n; ++i) {
            	float grad = gData[i];

            	// update first  estimate
            	mData[i] =beta1_ * mData[i] +(1.0f - beta1_) * grad;

            	// update second moment estimate
            	vData[i] = beta2_ * vData[i] +(1.0f - beta2_) * grad * grad;

            	// bias correction!
            	float m =mData[i] /(1.0f - beta1Pow);

            	float v = vData[i] / (1.0f - beta2Pow);

            	// update the parameter
            	pData[i] -=
                learningRate_ *m / (std::sqrt(v) + 1e-8f);
        	}
    	}
} // step


/**
 *@brief retrieves /initializes optimizer state for a parameter
 *
 * each parameter maintains:
 *  - m = first moment
 *  - v = second moment
 *
 * if parameter is new, initializes zero tensors for both
 *
 *@param param parameter to retrieve state for
 *@return reference to optimizer state
 */
Optimizer::OptimizerState& Optimizer::get_or_create_state_(Parameter& param){

   	 auto it = state_.find(&param);

   	if(it != state_.end()) {
        	return it->second;
	}
	// set up tensors
   	 Tensor m = Tensor::zeros(param.data().shape(),false);
    	 Tensor v = Tensor::zeros(param.data().shape(), false);

    	auto final = state_.emplace(&param,OptimizerState{std::move(m), std::move(v)});

    return final.first->second;
}

} //namespace nn
