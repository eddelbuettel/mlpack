/**
 * @file bindings/duckdb/print_serialize_output_util.hpp
 * @author Dirk Eddelbuettel
 *
 * Print the serialize utility in a duckdb binding file for a given parameter.
 *
 * mlpack is free software; you may redistribute it and/or modify it under the
 * terms of the 3-clause BSD license.  You should have received a copy of the
 * 3-clause BSD license along with mlpack.  If not, see
 * http://www.opensource.org/licenses/BSD-3-Clause for more information.
 */
#ifndef MLPACK_BINDINGS_DUCKDB_PRINT_SERIALIZE_OUTPUT_UTIL_HPP
#define MLPACK_BINDINGS_DUCKDB_PRINT_SERIALIZE_OUTPUT_UTIL_HPP

#include <mlpack/bindings/util/strip_type.hpp>

namespace mlpack {
namespace bindings {
namespace duckdb {

/**
 * If the type is not serializable and not arma, print nothing.
 */
template<typename T>
void PrintSerializeOutputUtil(
    util::ParamData& /* d */,
    const std::enable_if_t<!arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<!HasSerialize<T>::value>* = 0)
{
  // Do Nothing.
}

/**
 * Matrices are serializable but here we also print nothing.
 */
template<typename T>
void PrintSerializeOutputUtil(
    util::ParamData& /* d */,
    const std::enable_if_t<arma::is_arma_type<T>::value>* = 0)
{
  // Do Nothing.
}

/**
 * For non-matrix serializable types we need to print something.
 */
template<typename T>
void PrintSerializeOutputUtil(
    util::ParamData& d,
    const std::enable_if_t<!arma::is_arma_type<T>::value>* = 0,
    const std::enable_if_t<HasSerialize<T>::value>* = 0)
{
  /**
   * This gives us code like:
   *
   *     auto model = p.Get<mlpack::_ParamModel_*>("_var_");
   *     std::string sermod = SerializeObject<mlpack::_ParamModel_>(*model);
   *     store_model(context, resdata.model, sermod);
   */
  std::cout << "  // " << d.name << std::endl;
  std::cout << "  auto model = p.Get<mlpack::" << d.cppType << "*>(\"" << d.name << "\");" << std::endl;
  std::cout << "  std::string sermod = SerializeObject<mlpack::" << d.cppType << ">(*model);" << std::endl;
  std::cout << "  store_model(context, resdata.model, sermod);" << std::endl;
}

/**
 * @param d Parameter data struct.
 * @param * (input) Unused parameter.
 * @param * (output) Unused parameter.
 */
template<typename T>
void PrintSerializeOutputUtil(util::ParamData& d,
                        const void* /*input*/,
                        void* /* output */)
{
  PrintSerializeOutputUtil<std::remove_pointer_t<T>>(d);
}

} // namespace duckdb
} // namespace bindings
} // namespace mlpack

#endif
