#include <stdio.h>
#include "blis.h"
#include <time.h>
#include <unistd.h> 

int main( int argc, char** argv )
{

	dim_t m, n, k;
	inc_t rsa, csa;
	inc_t rsb, csb;
	inc_t rsc, csc;
	struct timespec start, end;

	double* a;
	double* b;
	double* c;
	double  alpha, beta;

	printf("BLIS is utilizing %lld threads.\n", (long long)bli_thread_get_num_threads());

	for (size_t i = 2000; i < 20000; i+=1000)
	{
		double cpu_speed=3.4;
		dim_t s= (dim_t)i;
		m = s; n = s; k = s;
		rsc = 1; csc = m;
		rsa = 1; csa = m;
		rsb = 1; csb = k;
		c = malloc( m * n * sizeof( double ) );
		a = malloc( m * k * sizeof( double ) );
		b = malloc( k * n * sizeof( double ) );

		alpha = 1.0;
		beta  = 0;

		bli_drandm( 0, BLIS_DENSE, m, k, a, rsa, csa );
		bli_drandm( 0, BLIS_DENSE, k, n, b, rsb, csb );
		clock_gettime(CLOCK_MONOTONIC, &start);

		bli_dgemm( BLIS_NO_TRANSPOSE, BLIS_NO_TRANSPOSE,
				m, n, k, &alpha, a, rsa, csa, b, rsb, csb,
							&beta, c, rsc, csc );

		clock_gettime(CLOCK_MONOTONIC, &end);
		double time_taken = (end.tv_sec - start.tv_sec) + 
							(end.tv_nsec - start.tv_nsec) / 1e9;

		printf("Time: %f\n", time_taken);
		int threads=(int)bli_thread_get_num_threads();
		double op=2*m*n*k;
		double flops_needed=(op/time_taken);
		printf("Flops_done %.0f\n",flops_needed);
		double cpu_speed=cpu_speed*1000*1000*1000* threads * 4 * 2 * 2;
		double percent=(flops_needed/cpu_speed)*100;
		printf("Efficency %.0f\n",percent);

		free( a );
		free( b );
		free( c );
		sleep(3);
	}

    return 0;
    }
