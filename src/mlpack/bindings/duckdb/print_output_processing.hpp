/**
 * @file bindings/duckdb/print_output_processing.hpp
 * @author Dirk Eddelbuettel
 *
 * Print the output processing in a duckdb binding file for a given parameter.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef MLPACK_BINDINGS_DUCKDB_PRINT_OUTPUT_PROCESSING_HPP
#define MLPACK_BINDINGS_DUCKDB_PRINT_OUTPUT_PROCESSING_HPP

#include <mlpack/prereqs.hpp>
//#include "get_type.hpp"

namespace mlpack {
namespace bindings {
namespace duckdb {

/**
 * Print output processing for a regular parameter type.
 */
template<typename T>
void PrintOutputProcessing(
    util::ParamData& d,
    const std::enable_if_t<!arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<!HasSerialize<T>::value>* = 0,
    const std::enable_if_t<!std::is_same_v<T,
        std::tuple<DatasetInfo, arma::mat>>>* = 0)
{
  // nothing to do as we only return arma types, should not be reached
  // removing the code creates some compiler noise
  std::cout << "  // xxx: " << d.name << " - " << d.cppType << std::endl;
}

/**
 * Print output processing for a Row<size_t> type
 */
template<typename T>
void PrintOutputProcessing(
    util::ParamData& d,
    const std::enable_if_t<arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<std::is_same_v<T, arma::Row<size_t>>>* = 0)
{
  std::cout << "  // arma Row<size_t>: " << d.name << std::endl;
  std::cout << "  " << d.cppType << " pred = p.Get<" << d.cppType
            << ">(\"" << d.name << "\");" << std::endl;
  std::cout << "  idx_t n = pred.n_elem;" << std::endl;
  std::cout << "  output.SetChildCardinality(n);" << std::endl;
  std::cout << "  for (idx_t i = 0; i < n; i++) {" << std::endl;
  std::cout << "    output.data[0].SetValue(i, (int32_t)pred[i]);"
            << std::endl;
  std::cout << "  }" << std::endl;
}

/**
 * Print output processing for a matrix type (that is not info type)
 */
template<typename T>
void PrintOutputProcessing(
    util::ParamData& d,
    const std::enable_if_t<arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<!std::is_same_v<T,
        arma::Row<size_t>>>* = 0)
{
  std::cout << "  // arma mat: " << d.name << std::endl;
  std::cout << "  " << d.cppType << " prob = p.Get<" << d.cppType
            << ">(\"" << d.name << "\");" << std::endl;
  std::cout << "  idx_t n = prob.n_cols;" << std::endl;
  std::cout << "  output.SetChildCardinality(n);" << std::endl;
  std::cout << "  for (idx_t i = 0; i < n; i++) {" << std::endl;
  std::cout << "    output.data[0].SetValue(i, prob.col(i).max());"
            << std::endl;
  std::cout << "  }" << std::endl;
}

/**
 * Print output processing for a matrix with info type.
 */
template<typename T>
void PrintOutputProcessing(
    util::ParamData& d,
    const std::enable_if_t<std::is_same_v<T,
        std::tuple<DatasetInfo, arma::mat>>>* = 0)
{
  // TODO maybe ?
  // A little no-op code quietens the compiler.
  // We do not have any processing for this type.
  if (d.required) {
    d.required = false;
  }
}

/**
 * Print output processing for a serializable model.
 */
template<typename T>
void PrintOutputProcessing(
    util::ParamData& d,
    const std::enable_if_t<!arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<HasSerialize<T>::value>* = 0)
{
  /**
   * This gives us code like:
   *
   *     auto model = p.Get<mlpack::_ParamModel_*>("_var_");
   *     std::string sermod = SerializeObject<mlpack::_ParamModel_>(*model);
   *     output.SetChildCardinality(1);
   *     output.data[0].SetValue(0, "model");
   *     output.data[1].SetValue(0, sermod);
   *
   */
  std::cout << "  // " << d.name << std::endl;
  std::cout << "  auto model = p.Get<mlpack::" << d.cppType << "*>(\""
            << d.name << "\");" << std::endl;
  std::cout << "  std::string sermod = SerializeObject<mlpack::" << d.cppType
            << ">(*model);" << std::endl;
  std::cout << "  output.SetChildCardinality(1);" << std::endl;
  std::cout << "  output.data[0].SetValue(0, \"model\");" << std::endl;
  std::cout << "  output.data[1].SetValue(0, sermod);" << std::endl;
}

/**
 * @param d Parameter data struct.
 * @param * (input) Unused parameter.
 * @param * (output) Unused parameter.
 */
template<typename T>
void PrintOutputProcessing(util::ParamData& d,
                           const void* /* input */,
                           void* /* output */)
{
  PrintOutputProcessing<std::remove_pointer_t<T>>(d);
}

} // namespace duckdb
} // namespace bindings
} // namespace mlpack

#endif
