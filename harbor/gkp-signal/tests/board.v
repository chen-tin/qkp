// SPI mode 0. Each transaction is 48 clocks: opcode, sample (big endian),
// padding byte, response (big endian). Reset affects the stream, not just SPI.
module board(input clk, input cs_n, input mosi, output miso);
    reg [5:0] count;
    reg [7:0] command;
    reg [15:0] incoming, outgoing;
    wire [15:0] correction;
    wire accept = !cs_n && count == 23;
    decoder core(.clk(clk), .reset(accept && command == 0),
                 .valid(accept && command == 1), .sample({incoming[14:0],mosi}),
                 .correction(correction));
    always @(posedge clk or posedge cs_n) begin
        if (cs_n) count <= 0;
        else if (count < 48) count <= count + 1;
    end
    always @(posedge clk) begin
        if (!cs_n) begin
            if (count < 8) command <= {command[6:0], mosi};
            if (count >= 8 && count < 24) incoming <= {incoming[14:0], mosi};
            if (count == 24) outgoing <= correction;
            else if (count >= 32) outgoing <= {outgoing[14:0], 1'b0};
        end
    end
    assign miso = !cs_n && count >= 32 && count < 48 && outgoing[15];
endmodule
