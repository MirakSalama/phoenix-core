#include <aie_api/aie.hpp>
extern "C" void relay(int *a,int *b){
 for(int i=0;i<1024;i+=16)aie::store_v(b+i,aie::load_v<16>(a+i));
}
