module spi_tb;
    reg clk=0, cs_n=0, mosi=0;
    wire miso;
    board dut(clk, cs_n, mosi, miso);
    integer cmd, sample, i, rc;
    reg [47:0] tx;
    reg [15:0] rx;
    initial begin
        #2; cs_n=1; #2;
        while (1) begin
            rc = $fscanf(32'h80000000, "%d %d", cmd, sample);
            if (rc != 2) $finish;
            tx = {cmd[7:0], sample[15:0], 24'd0};
            rx=0; cs_n=0;
            for (i=47; i>=0; i=i-1) begin
                mosi=tx[i]; #5;
                if (i<16) rx={rx[14:0],miso};
                clk=1; #5; clk=0;
            end
            cs_n=1; #2;
            $display("%h",rx); $fflush();
        end
    end
endmodule
