/**
 * @file bindings/duckdb/print_duckdb.cpp
 *
 * Implementation of utility PrintDuckDB() function.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#include "print_duckdb.hpp"
#include <mlpack/core/util/hyphenate_string.hpp>

#include <set>

using namespace mlpack::util;
using namespace std;

namespace mlpack {
namespace bindings {
namespace duckdb {

extern std::string programName;

// temporary flag to show more data structures while we still work on this
#define verboseMode 0

/**
 * Print the code for a DuckDB binding to stdout.
 *
 * This function should ideally print all of the code in, e.g.,
 * mlpack_random_forest.cpp.
 */
void PrintDuckDB(const string& bindingName,
                 const string& functionName,
                 const string& camelName,
                 const string& directoryName)
{
  Params p = IO::Parameters(bindingName);
  //const BindingDetails& doc = p.Doc();

  // The canonical CamelCase binding name (e.g. "RandomForestTrain") as
  // computed by CMake from PROGRAM_NAME.  Used to form the table-function
  // name so the generated .cpp matches the generated header.
  const string tableFunctionName = string("Mlpack") + "Binding" +
    camelName + "TableFunction";

  map<string, ParamData>& parameters = p.Parameters();
  using ParamIter = map<string, ParamData>::iterator;

  // I kept this loop from the Julia code; it could be useful and is a decent
  // example of the type of code to write to generate the bindings correctly.
  //
  // First, let's get a list of input and output options.  We'll take two passes
  // so that the required input options are the first in the list.
  vector<string> inputOptions, outputOptions;
  for (ParamIter it = parameters.begin(); it != parameters.end(); ++it)
  {
    ParamData& d = it->second;
    if (d.input && d.required)
    {
      // Ignore some parameters.
      if (d.name != "help" && d.name != "info" && d.name != "version")
        inputOptions.push_back(it->first);
    }
    else if (!d.input)
    {
      outputOptions.push_back(it->first);
    }
  }

  for (ParamIter it = parameters.begin(); it != parameters.end(); ++it)
  {
    ParamData& d = it->second;
    if (d.input && !d.required && d.name != "help" && d.name != "info" &&
        d.name != "version")
      inputOptions.push_back(it->first);
  }

  // The first thing in these files seems to be the inclusion of the header.
  cout << "#define BINDING_TYPE BINDING_TYPE_DUCKDB" << endl;
  cout << "#include \"mlpack/methods/" + directoryName + "/" +
    functionName + "_main.cpp\"" << endl;
  // NOTE: technically this is unnecessary, the _main.cpp file above should
  // include everything that it needs.
  cout << "#include \"mlpack_binding_" << functionName + ".hpp\"" << endl;
  cout << endl;

  cout << "namespace duckdb {" << endl;
  cout << endl;

  // Then everything else goes here!
  //
  // I think it could be really helpful to look at
  // src/mlpack/bindings/R/print_R.cpp to get an idea of, for instance, how to
  // print the names and types of all the input parameters.
  //
  // Take a look also at duckdb_option.hpp and get_param.hpp.
  //
  // Here's a really simple example loop, it doesn't print valid C++ code, but
  // you can look at the generated .cpp to get an idea of how to use these
  // function maps.
#if verboseMode
  for (const std::string& paramName : inputOptions)
  {
    std::string result;
    ParamData& d = parameters.at(paramName);
    p.functionMap[d.tname]["DefaultParam"](d, NULL, (void*) &result);

    cout << "// Parameter name: " << paramName
         << "; default value: " << result
         << "; type: " << d.cppType
         << "; tname: " << d.tname << endl;
  }
  cout << endl;
#endif

  cout << "void " << tableFunctionName << "(ClientContext &context, "
       << "TableFunctionInput &data_p, DataChunk &output) {" << endl;
  cout << "  // documented in the duckdb mlpack extension examples" << endl;
  cout << "  bool silent = get_setting<bool>(context, \"mlpack_silent\");"
       << endl;
  cout << endl;
  cout << "  auto &resdata = const_cast<MlpackModelData &>"
       << "(data_p.bind_data->Cast<MlpackModelData>());" << endl;
  cout << endl;

  cout << "  // if we have been called, return nothing" << endl;
  cout << "  if (resdata.data_returned) {" << endl;
  cout << "    output.SetChildCardinality(0);" << endl;
  cout << "    return;" << endl;
  cout << "  }" << endl;
  cout << endl;

  cout << "  // Access parameters from corresponding table" << endl;
  cout << "  std::map<std::string, std::string> params = "
    "get_parameters(context, resdata.parameters);" << endl << endl;

  cout << "  // Create an empty parameters object that we will fill..."
       << endl;
  cout << "  mlpack::util::Params p(mlpack::IO::Parameters(\""
       << bindingName << "\"));" << endl;
  cout << "  // Create an empty timers object we'll pass to the binding."
       << endl;
  cout << "  mlpack::util::Timers t;" << endl;
  cout << endl;

  // Params p;
  std::map<std::string, ParamData> params = p.Parameters();
  ParamData om = params["output_model"]; // only for train
  ParamData im = params["input_model"];  // for classify

  for (const std::string& paramName : inputOptions)
  {
    ParamData& d = parameters.at(paramName);
    if (!d.required
        && (d.name == "labels" || d.name == "training_responses")
        && (functionName == "adaboost_train" ||
            functionName == "decision_tree_train" ||
            functionName == "linear_regression_train" ||
            functionName == "logistic_regression_train" ||
            functionName == "linear_svm_train" ||
            functionName == "nbc_train"))
    {
      d.required = true;        // override req'd for NBC, Adaboost,...
    }
    p.functionMap[d.tname]["PrintInputProcessing"](d, NULL, NULL);
  }
  cout << endl;

  cout << "  // Now call the binding." << endl;
  cout << "  " << bindingName << "(p, t);" << endl;
  cout << endl;

  for (const std::string& paramName : outputOptions)
  {
    ParamData& d = parameters.at(paramName);
    p.functionMap[d.tname]["PrintOutputProcessing"](d, NULL, NULL);
  }

#if verboseMode
  cout << endl;
  cout << "  // desc:  " << om.desc << im.desc << endl;
  cout << "  // name:  " << om.name << im.name << endl;
  cout << "  // tname: " << om.tname << im.tname << endl;
  cout << "  // type:  " << om.cppType << im.cppType << endl;

  cout << "  // " << bindingName << " "
       << functionName << " "
       << camelName << " "
       << CamelNameToMethod(camelName) << endl;
#endif

  cout << "  resdata.data_returned = true; // mark that we have been called"
       << endl;
  cout << "}" << endl;

  cout << endl;
  cout << "} // namespace duckdb" << endl;
}

} // namespace duckdb
} // namespace bindings
} // namespace mlpack
