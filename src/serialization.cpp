#include "serialization.h"
#include <stdexcept>
#include <fstream>


namespace nn  {

/**
 *@brief write parameter tensors to binary file to save them for later, each param tensor val are * * 
 *@briefwritten in squence
 *
 * @param path file path fop saving the model
 * @param parameters list of model parameters to serialize
 * @throws runtime_error if the file cannot be opened
 */

void Serialization::save(const std::string& path, const std::vector<Parameter*>& parameters){

    	// open file (opens it in binary
    	std::ofstream file(path,std::ios::binary);

    	// throw runtime err for unopenable file
    	if(!file)
        	throw std::runtime_error("failed to open file ");

    	// iterator variable
    	std::size_t iter = 0 ;

    	// get number of params
    	const std::size_t total = parameters.size();

    	// go through all params
   	 while(iter < total){

        	// curr param
       	 	Parameter* param = parameters[iter];

        	if(param){
			// set up
            		Tensor& tensor = param->data();
            		i64 elements = tensor.numel();
            		const float* rawData = tensor.data();

            		// write tensor size first & this allows load() to verify correct shape
            		file.write(reinterpret_cast<const char*>(&elements),sizeof(i64));

            		//writes raw data to fiile
            		file.write(reinterpret_cast<const char*>(rawData),elements*sizeof(float));
        	}

        // go next param
        ++iter;
    	}
}


/**
 * @brief load model param from a binary file, restore param tensors from save file
 * @brief make sure loaded tensors match parameters
 * @param path file path to load the model from
 * @param parameters list of parameters to populate
 * @throws runtime_error if file cannot be opened or shapes mismatch
 */

void Serialization::load(const std::string& path, const std::vector<Parameter*>& parameters){

    	// open file
    	std::ifstream file(path,std::ios::binary);

    	// if file is unable to be open, throw runtime err
    	if(!file)
        	throw std::runtime_error("failed to open file ");

    	// iterator variable
    	std::size_t iter = 0;

    	// number of params
    	const std::size_t total = parameters.size();

    	// go through all params
    	while(iter < total){

        	// curr param
        	Parameter* param = parameters[iter];

        	
        	if(param){

            		//set up and read file
            		Tensor& tensor = param->data();
            		i64 elements;
			 file.read(reinterpret_cast<char*>(&elements),sizeof(i64));

            		// check tensor shape
            		if(elements != tensor.numel()) {
                		throw std::runtime_error("parameter shape mismatchs!");
			}

            		// tensor storage
            		float* rawData = tensor.data();

            	// read float values into tensor memory
            	file.read(reinterpret_cast<char*>(rawData),elements * sizeof(float));
        	}

        // iterate
        ++iter;
    	}
}

} // namespace nn
