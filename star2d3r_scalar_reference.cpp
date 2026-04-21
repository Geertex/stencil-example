#include <cstdio>
#include <cmath>
#include <omp.h>
#include <iomanip>
#include <sstream>
#include <iostream>
#include <fstream>
#include <cmath>
#include <stdio.h>
#include <string>
#include <vector>
#include <cstdlib>
#include <cstring>

#include "data/saved_data.h"

void calc_rgb_values(int& red, int& green, int& blue, double value){
    const double max = 1024;
    const double min = 0.0;
    double relative_heat = 6 * (value - min) / (max - min);

    int black = 255.0*(1.0 - relative_heat);
    if (black < 0) black=0;

    blue = ((int) 255.0*(3.0 - relative_heat));
    red = (int) 255.0*(relative_heat - 3.0);

    int white = 255.0*(relative_heat - 5.0);
    if (white < 0) white=0;

    if (blue < 0) blue=0;
    if (red < 0) red=0;

    green = 510 - blue - red;
    if (green < 0) green=0;

    blue += white;
    green += white;

    if (blue > 255) blue = 255 - black;
    if (red > 255) red=255;
    if (green > 255) green=255;

    // if(x==0){
    //     printf("y %d, ",y);
    //     printf("b %d, ",b);
    //     printf("g %d, ",g);
    //     printf("r %d\n",r);
    // }
}

void print_data_image(int data_height, int data_width, std::vector<double>& data, std::string post_fix){
    FILE *f;
    unsigned char *img = NULL;
    int filesize = 54 + 3*data_width*data_height;

    img = (unsigned char *)malloc(3*data_width*data_height);
    memset(img,0,3*data_width*data_height);
    
    for(int y=0;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;

            int r = 0;
            int g = 0;
            int b = 0;

            calc_rgb_values(r, g, b, data[idx]);

            img[(x+y*data_width)*3+2] = (unsigned char)(r);
            img[(x+y*data_width)*3+1] = (unsigned char)(g);
            img[(x+y*data_width)*3+0] = (unsigned char)(b);
        }
    }

    unsigned char bmpfileheader[14] = {'B','M', 0,0,0,0, 0,0, 0,0, 54,0,0,0};
    unsigned char bmpinfoheader[40] = {40,0,0,0, 0,0,0,0, 0,0,0,0, 1,0, 24,0};
    unsigned char bmppad[3] = {0,0,0};

    bmpfileheader[ 2] = (unsigned char)(filesize    );
    bmpfileheader[ 3] = (unsigned char)(filesize>> 8);
    bmpfileheader[ 4] = (unsigned char)(filesize>>16);
    bmpfileheader[ 5] = (unsigned char)(filesize>>24);

    bmpinfoheader[ 4] = (unsigned char)(data_width     );
    bmpinfoheader[ 5] = (unsigned char)(data_width>>  8);
    bmpinfoheader[ 6] = (unsigned char)(data_width>> 16);
    bmpinfoheader[ 7] = (unsigned char)(data_width>> 24);
    bmpinfoheader[ 8] = (unsigned char)(data_height    );
    bmpinfoheader[ 9] = (unsigned char)(data_height>> 8);
    bmpinfoheader[10] = (unsigned char)(data_height>>16);
    bmpinfoheader[11] = (unsigned char)(data_height>>24);


    char buffer[256];
    std::snprintf(buffer, sizeof(buffer), "stencil_workload/images/img-%s.bmp", post_fix.c_str());
    std::string filename(buffer);
    f = fopen(buffer,"wb");
    fwrite(bmpfileheader,1,14,f);
    fwrite(bmpinfoheader,1,40,f);
    for(int i=0; i<data_height; i++)
    {
        fwrite(img+(data_width*(data_height-i-1)*3),3,data_width,f);
        fwrite(bmppad,1,(4-(data_width*3)%4)%4,f);
    }

    free(img);
    fclose(f);
}

void video_data_frame(int data_height, int data_width, std::vector<double>& data, FILE* ffmpeg_pipe){
    unsigned char *img = NULL;
    img = (unsigned char *)malloc(3*data_width*data_height);
    memset(img,0,3*data_width*data_height);

    for(int y=0;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;

            int r = 0;
            int g = 0;
            int b = 0;
            
            calc_rgb_values(r, g, b, data[idx]);

            img[(x+y*data_width)*3+0] = (unsigned char)(r);
            img[(x+y*data_width)*3+1] = (unsigned char)(g);
            img[(x+y*data_width)*3+2] = (unsigned char)(b);
        }
    }

    fwrite(img, 1, 512*512*3, ffmpeg_pipe);
}

void iterate_hot_pixel(int data_height, int data_width, int time_step, std::vector<double>& input_data){
    const int center_x = data_width / 2;
    const int center_y = data_height / 2;
    const double radius = data_width / 4.0;

    double speed = 0.005; 
    double theta = time_step * speed;

    int circ_x = (int)(center_x + radius * std::cos(theta));
    int circ_y = (int)(center_y + radius * std::sin(theta));

    int idx = circ_y * data_width + circ_x;

    for(int y=-7;y<8;y++){
        int offset = y * data_width;
        for(int x=-7;x<8;x++){
            input_data[idx+offset+x] = 9000.0;
        }
    }
}

void star2d3r_stencil(int data_height, int data_width, int time_steps,
                      std::vector<double>& input_data,
                      std::vector<double>& output_data,
                      FILE* ffmpeg_pipe){
    int radius = 3;
    double c0 = 1.0/3.0;
    double c1 = 1.0/3.0/6.0;
    double c2 = 1.0/3.0/6.0;
    double c3 = 1.0/3.0/6.0;

    const int s1 = data_width;
    const int s2 = 2 * data_width;
    const int s3 = 3 * data_width;

    for(int t = 0; t < time_steps; t++){
        #pragma omp parallel for schedule(static)
        for(int y=radius;y<data_height-radius;y++){
            int offset = y * data_width;
            for(int x=radius;x<data_width-radius;x++){
                int idx = offset + x;
                double accumulator = c0 * input_data[idx];

                accumulator       += c1 * (input_data[idx-s1]+input_data[idx-1]+input_data[idx+s1]+input_data[idx+1]);
                accumulator       += c2 * (input_data[idx-s2]+input_data[idx-2]+input_data[idx+s2]+input_data[idx+2]);
                accumulator       += c3 * (input_data[idx-s3]+input_data[idx-3]+input_data[idx+s3]+input_data[idx+3]);

                output_data[idx] = accumulator;
            }
        }

        // iterate_hot_pixel(data_height, data_width, t, output_data);

        if (t < time_steps - 1) {
            input_data.swap(output_data);
        }

        // std::ostringstream ss;
        // ss << std::setfill('0') << std::setw(5) << t;
        // std::string s = ss.str();
        // print_data_image(data_height, data_width, output_data, s);

        if(t%1==0){ //fps reduction for long simulations
            video_data_frame(data_height, data_width, output_data, ffmpeg_pipe);
        }
    }
    // print_data_image(data_height, data_width, output_data, "final");
}

void fill_memory(int data_height, int data_width, std::vector<double>& data){
    for(int y=0;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] =0.0;
        }
    }
}

void fill_memory_hot_floor(int data_height, int data_width, std::vector<double>& data){
    for(int y=0;y<data_height-3;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] = 0.0;
        }
    }
    for(int y=data_height-3;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] = 500.0;
        }
    }
}

void fill_memory_diag_triangles(int data_height, int data_width, std::vector<double>& data){
    for(int y=0;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            if((x%16 - y%16) < 1){
                data[idx] = (((double)x)+((double)y));
            }
            else {
                data[idx] = 0.0;
            }
        }
    }
}

void fill_memory_hot_floor_and_ceiling(int data_height, int data_width, std::vector<double>& data){
    for(int y=0;y<3;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] =9000.0;
        }
    }
    for(int y=3;y<data_height-3;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] = 0.0;
        }
    }
    for(int y=data_height-3;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] =9000.0;
        }
    }
}

void fill_memory_cross(int data_height, int data_width, std::vector<double>& data){
    for(int y=0;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] = 0.0;
        }
    }
    for(int y=data_height/2-3;y<data_height/2+3;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] = 500.0;
        }
    }
    for(int x=data_width/2-3;x<data_width/2+3;x++){
        for(int y=0;y<data_height;y++){
            int idx = y * data_width + x;
            data[idx] = 500.0;
        }
    }
}

void fill_memory_hot_corners(int data_height, int data_width, std::vector<double>& data){
    for(int y=0;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<data_width;x++){
            int idx = offset + x;
            data[idx] = 0.0;
        }
    }
    int corner_size = 128;
    for(int y=0;y<corner_size;y++){
        int offset = y * data_width;
        for(int x=0;x<corner_size;x++){
            int idx = offset + x;
            data[idx] = 500.0;
        }
    }
    for(int y=data_height-corner_size;y<data_height;y++){
        int offset = y * data_width;
        for(int x=0;x<corner_size;x++){
            int idx = offset + x;
            data[idx] = 500.0;
        }
    }
    for(int y=0;y<corner_size;y++){
        int offset = y * data_width;
        for(int x=data_width-corner_size;x<data_width;x++){
            int idx = offset + x;
            data[idx] = 500.0;
        }
    }
    for(int y=data_height-corner_size;y<data_height;y++){
        int offset = y * data_width;
        for(int x=data_width-corner_size;x<data_width;x++){
            int idx = offset + x;
            data[idx] = 500.0;
        }
    }
}

void export_to_header(const std::string& filename, const std::vector<double>& data) {
    std::ofstream out(filename);
    
    out << "#ifndef DATA_SNAPSHOT_H\n#define DATA_SNAPSHOT_H\n\n";
    out << "static const double saved_data[] = {\n";
    
    // Set precision so you don't lose data quality
    out << std::scientific << std::setprecision(17);

    for (size_t i = 0; i < data.size(); ++i) {
        out << data[i] << (i == data.size() - 1 ? "" : ", ");
        
        // Add a newline every 8 numbers so the file is readable
        if ((i + 1) % 8 == 0) out << "\n";
    }

    out << "\n};\n\n#endif";
    out.close();
}

std::vector<double> load_binary(const std::string& filename, size_t num_elements) {
    // 1. Open the file
    std::ifstream in(filename, std::ios::binary);
    
    if (!in) {
        std::cerr << "Error: Could not open " << filename << " for reading!" << std::endl;
        return {};
    }

    // 2. Prepare the vector
    std::vector<double> data(num_elements);

    // 3. Read the raw bytes
    in.read(reinterpret_cast<char*>(data.data()), num_elements * sizeof(double));

    // 4. Check if we actually read enough bytes
    if (in.gcount() != (std::streamsize)(num_elements * sizeof(double))) {
        std::cerr << "Warning: Read " << in.gcount() << " bytes, but expected " 
                  << num_elements * sizeof(double) << std::endl;
    }

    in.close();
    return data;
}

void export_binary(const std::string& filename, const std::vector<double>& data) {
    // Open in binary mode
    std::ofstream out(filename, std::ios::out | std::ios::binary);
    
    if (!out) {
        // Handle error: could not open file
        return;
    }

    // Write the raw bytes: 
    // 1. Point to the start of the data
    // 2. Specify the total size in bytes (number of doubles * 8)
    out.write(reinterpret_cast<const char*>(data.data()), data.size() * sizeof(double));
    
    out.close();
}

int main()
{
    const int data_height = 512;
    const int data_width = 512;
    size_t total_elements = data_width * data_height;
    int time_steps = 5;

    std::vector<double> input_data(data_height * data_width, 0.0);
    std::vector<double> output_data(data_height * data_width, 0.0);
    // std::vector<double> input_data = load_binary("stencil_workload/data/input_data.bin", total_elements);
    // std::vector<double> output_data = load_binary("stencil_workload/data/output_data.bin", total_elements);

    fill_memory_diag_triangles(data_height, data_width, input_data);
    fill_memory_diag_triangles(data_height, data_width, output_data);
    printf("Memory is filled\n");

    // print_data_image(data_height, data_width, input_data, "my_saved_input_data");
    // print_data_image(data_height, data_width, output_data, "my_saved_output_data");

    // export_to_header("input_data", input_data);
    // export_binary("input_data", input_data);

    FILE* ffmpeg_pipe = popen("ffmpeg -y -f rawvideo -pix_fmt rgb24 -s 512x512 -r 60 -i - -c:v libx264 -crf 18 -pix_fmt yuv420p stencil_workload/videos/simulation.mp4", "w");
    star2d3r_stencil(data_height, data_width, time_steps, input_data, output_data, ffmpeg_pipe);
    pclose(ffmpeg_pipe);

    // export_to_header("output_data", output_data);
    export_binary("output_data", output_data);

    return 0;
}
