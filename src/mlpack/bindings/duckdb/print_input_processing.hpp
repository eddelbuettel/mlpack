/**
 * @file bindings/duckdb/print_input_processing.hpp
 * @author Dirk Eddelbuettel
 *
 * Print code to handle input arguments for duckdb binding.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef MLPACK_BINDINGS_DUCKDB_PRINT_INPUT_PROCESSING_IMPL_HPP
#define MLPACK_BINDINGS_DUCKDB_PRINT_INPUT_PROCESSING_IMPL_HPP

#include <mlpack/bindings/util/strip_type.hpp>
//#include "get_type.hpp"
#include <mlpack/prereqs.hpp>

namespace mlpack {
namespace bindings {
namespace duckdb {

/**
 * Print input processing for a standard option type.
 */
template<typename T>
void PrintInputProcessing(
    util::ParamData& d,
    const std::enable_if_t<!arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<!HasSerialize<T>::value>* = 0,
    const std::enable_if_t<!std::is_same_v<T,
        std::tuple<DatasetInfo, arma::mat>>>* = 0)
{
  /**
   * This gives us code like:
   *
   *   if (params.count(_name_) > 0) {
   *     p.Get<_type_>("maximum_depth") = std::_type_to_convert_(params[_name_]);
   *     p.SetPassed(_name_);
   *   }
   *
   * In the base of boolean it becomes
   *
   *   if (params.count(_name_) > 0) {
   *     p.Get<bool>(_name_) = (params[_name_] == "true" ? true : false);
   *     p.SetPassed(_name_);
   *   }

   */
  std::cout << "  // standard option: " << d.name << std::endl;
  std::cout << "  if (params.count(\"" << d.name << "\") > 0) {" << std::endl;
  std::cout << "     p.Get<" << d.cppType << ">(\"" << d.name << "\") = ";

  // convert it or double from string, nothing for bool,
  // error (for now) for others
  if (d.cppType == "int") std::cout << "std::stoi";
  else if (d.cppType == "double") std::cout << "std::stod";
  else if (d.cppType != "bool") std::logic_error("Not implemented");

  std::cout << "(params[\"" << d.name << "\"]";

  // bool uses ternary operator to assign true or false
  if (d.cppType == "bool") std::cout << " == \"true\" ? true : false";

  std::cout << ");" << std::endl;
  std::cout << "     p.SetPassed(\"" << d.name << "\");" << std::endl;
  std::cout << "  }"  << std::endl;
}

/**
 * Print input processing for a Row<size_t> column type.
 */
template<typename T>
void PrintInputProcessing(
    util::ParamData& d,
    const std::enable_if_t<arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<std::is_same_v<T, arma::Row<size_t>>>* = 0)
{
  if (d.required)   // just in case, there should not be a non-required case
  {
    std::cout << "  // Row<size_t>, required: " << d.name << std::endl;
    std::cout << "  // Dependent variable i.e. '" << d.name << "'" << std::endl;
    std::cout << "  // double here because of macos arm64 linker for duckdb."
              << std::endl;
    std::cout << "  arma::Row<double> vecdbl = "
      "get_armadillo_row<double>(context, resdata.labels);" << std::endl;
    std::cout << "  arma::Row<size_t> vec = "
      "arma::conv_to<arma::Row<size_t>>::from(vecdbl);" << std::endl;
    std::cout << "  if (arma::min(vec) != 0)" << std::endl;
    std::cout << "    vec = vec - 1;" << std::endl;
    std::cout << "  p.Get<arma::Row<size_t>>(\"" << d.name << "\") = vec;"
              << std::endl;
    std::cout << "  p.SetPassed(\"" << d.name << "\");" << std::endl;
    std::cout << std::endl;
  }
}

/**
 * Print input processing for a rowvec (i.e. ROW) column type.
 */
template<typename T>
void PrintInputProcessing(
    util::ParamData& d,
    const std::enable_if_t<arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<std::is_same_v<T, arma::rowvec>>* = 0)
{
  if (d.required)   // just in case, there should not be a non-required case
  {
    std::cout << "  // rowvec, required: " << d.name << std::endl;
    std::cout << "  // Dependent variable i.e. '" << d.name << "'"
              << std::endl;
    std::cout << "  arma::rowvec vec = "
                 "get_armadillo_row<double>(context, resdata.labels);"
              << std::endl;
    std::cout << "  p.Get<arma::rowvec>(\"" << d.name << "\") = vec;"
              << std::endl;
    std::cout << "  p.SetPassed(\"" << d.name << "\");" << std::endl;
    std::cout << std::endl;
  }
}

/**
 * Print input processing for a matrix type.
 */
template<typename T>
void PrintInputProcessing(
    util::ParamData& d,
    const std::enable_if_t<arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<!std::is_same_v<T, arma::Row<size_t>>>* = 0,
    const std::enable_if_t<!std::is_same_v<T, arma::rowvec>>* = 0)
{
  if (d.required)   // just in case, there should not be a non-required case
  {
    std::cout << "  // matrix, required: " << d.name << std::endl;
    std::cout << "  // Explanatory variables i.e. '" << d.name << "'"
              << std::endl;
    std::cout << "  arma::mat dataset = ";
    if (d.noTranspose)
    {
      std::cout << "get_armadillo_matrix<double>(context, resdata.features);"
                << std::endl;
    }
    else
    {
      std::cout <<
        "get_armadillo_matrix_transposed<double>(context, resdata.features);"
                << std::endl;
    }
    // Main data set: either 'training' to 'train' on, or 'test' to 'classify'
    std::cout << "  p.Get<arma::mat>(\"" << d.name << "\") = dataset;"
              << std::endl;
    std::cout << "  p.SetPassed(\"" << d.name << "\");" << std::endl;
    std::cout << std::endl;
  }
}

/**
 * Print input processing for a matrix with info type.
 */
template<typename T>
void PrintInputProcessing(
    util::ParamData& d,
    const std::enable_if_t<std::is_same_v<T,
        std::tuple<DatasetInfo, arma::mat>>>* = 0)
{
  if (d.required)
  {
    /**
      * We take a shortcut as we (for now) only have the matrix part in SQL
      * tables, so we add an 'empty' dataset info object declaring no categorical
      * variables -- for now. The R bindings have an example how to 'count'
      * categorical info given typeinfo.
      */
    std::cout << "  // matrix with info, required :" << d.name << std::endl;
    std::cout << "  // Explanatory variables i.e. '" << d.name << "'"
              << std::endl;
    std::cout << "  arma::mat m = "
      "get_armadillo_matrix_transposed<double>(context, resdata.features);"
              << std::endl;
    std::cout << "  DatasetInfo d(m.n_rows);" << std::endl;
    std::cout << "  std::tuple<DatasetInfo, arma::mat> dm{d, m};" << std::endl;
    std::cout << "  p.Get<std::tuple<DatasetInfo, arma::mat>>(\"" << d.name <<
      "\") = dm;" << std::endl;
    std::cout << "  p.SetPassed(\"" << d.name << "\");" << std::endl;
    std::cout << std::endl;
  }
}

/**
 * Print input processing for a serializable type.
 */
template<typename T>
void PrintInputProcessing(
    util::ParamData& d,
    const std::enable_if_t<!arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<HasSerialize<T>::value>* = 0)
{
  if (d.required)
  {
    /**
     * This gives us code like:
     *
     *     std::string jsonmodel = retrieve_model(context, resdata.model);
     *     mlpack::_ParamModel_ model;
     *     UnserializeObject<mlpack::_ParamModel_>(jsonmodel, model);
     *     p.Get<mlpack::_ParamModel_*>("_var_") = &model;
     *     p.SetPassed("_var_");
     */
    std::cout << "  // " << d.name << std::endl;
    std::cout << "  std::string jsonmodel = retrieve_model(context, "
                 "resdata.model);"
              << std::endl;
    std::cout << "  mlpack::" << d.cppType << " model;" << std::endl;
    std::cout << "  UnserializeObject<mlpack::" << d.cppType
              << ">(jsonmodel, model);" << std::endl;
    std::cout << "  p.Get<mlpack::" << d.cppType << "*>(\"" << d.name
              << "\") = &model;" << std::endl;
    std::cout << "  p.SetPassed(\"" << d.name << "\");" << std::endl;
    std::cout << std::endl;
  }
}

/**
 * @param d Parameter data struct.
 * @param * (input) Unused parameter.
 * @param * (output) Unused parameter.
 */
template<typename T>
void PrintInputProcessing(util::ParamData& d,
                          const void* /* input */,
                          void* /* output */)
{
  PrintInputProcessing<std::remove_pointer_t<T>>(d);
}

} // namespace duckdb
} // namespace bindings
} // namespace mlpack

#endif
