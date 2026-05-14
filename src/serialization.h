//serialization.h


#pragma once

#include <string>
#include <vector>


#include "parameter.h" // include parameter

namespace nn  {
/**
 * @class Serialization
 *
 * @brief this class handles saving/loading of model params, this class writes to binary file
 * @brief allows models to reuse learned weights and avoid retraining (on same datasets )
 * 
 */

class Serialization {

public:

    	/**
     	 * @brief save file, rwite parameter tensor to binary file in a sequential order
     	 * @brief each param is written as its size, followed by the associated raw data
     	 * @param path file path to save the model
     	 * 
		 */
    	static void save(const std::string& path,const std::vector<Parameter*>& parameters);


    	/**
     	 * @brief load file, restores parameter tensors from the file, making sure data matches tensors
     	 * @param path file path to load the model
     	 * @param parameters list of parameters to populate
		  */
    	static void load(const std::string& path, const std::vector<Parameter*>& parameters);

};
} // namespace nn
